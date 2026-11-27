"""平滑档位更换的申请、盲评揭盲与换档服务。

调用顺序：

1. ``preview`` 在历史首件上按折外印版 Brier 排出备选档，供分析员试算；
2. ``create_application`` 冻结现用档、原子选出备选档、按批登记整组未揭盲批，
   并把两档对每件盲评首件的印版分冻结下来。盲评批不进入历史拟合；
3. ``unveil`` 逐批录入揭盲标签，揭盲前接口只返回批号、件数与状态，不返回
   标签或误差；全部揭盲后在同一临界区内算齐逐批 Brier 并给出结论；
4. 结论只有在每一批都不变差、且至少一批严格变好时才换档；若现用档已被
   其它申请换走，本次只留档，不改写现用档。

并发口径：批次用「批号唯一」的 ``active_key`` 约束占位，重叠申请整组拒绝，
不会部分开评；同批号同内容的重复提交返回原申请（仍认批号）。
"""

import hashlib
import json
import threading

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.constants.workflow import Role
from src.domain.tiers import (
    BATCH_UNVEILED,
    BATCH_WITHDRAWN,
    DEFAULT_TIER,
    OUTCOME_ARCHIVED,
    OUTCOME_KEPT,
    OUTCOME_SWITCHED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_OPEN,
    TierError,
    batch_fingerprint,
    normalize_batches,
    normalize_labels,
    predict_both,
    reference_from_dataset_rows,
    score_batches,
    select_candidate,
    validate_against_history,
)
from src.models.tier import SmoothingTierState, TierApplication, TierBatch
from src.services.catalog import get_dataset
from src.utils.time import utc_stamp

# 创建申请、揭盲收尾、撤回和换档共用一把进程内锁；跨进程仍由唯一约束兜底。
_LOCK = threading.RLock()
_STATE_ID = 1


def _checksum(rows) -> str:
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def current_weight(session) -> int:
    state = session.get(SmoothingTierState, _STATE_ID)
    return state.weight if state is not None else DEFAULT_TIER


def current_generation(session) -> int:
    state = session.get(SmoothingTierState, _STATE_ID)
    return state.generation if state is not None else 0


def _set_weight(session, weight: int, actor) -> None:
    state = session.get(SmoothingTierState, _STATE_ID)
    if state is None:
        session.add(SmoothingTierState(id=_STATE_ID, weight=weight, generation=1,
                                       updated_at=utc_stamp(),
                                       updated_by=actor.id if actor else None))
    else:
        state.weight = weight
        state.generation = (state.generation or 0) + 1
        state.updated_at = utc_stamp()
        state.updated_by = actor.id if actor else None


# ---------------------------------------------------------------------- 试算

def preview(session, dataset_id, candidates, incumbent=None):
    """只按历史折外印版 Brier 排备选档，不触碰任何盲评批。"""
    dataset = get_dataset(session, dataset_id)
    try:
        reference = reference_from_dataset_rows(dataset.rows)
    except TierError as error:
        raise ValueError(str(error)) from error
    active = current_weight(session) if incumbent is None else incumbent
    selection = select_candidate(reference, active, candidates)
    return {
        **selection.as_dict(),
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "reference_rows": len(reference),
        "reference_batches": len({row["batch_id"] for row in reference}),
    }


# ---------------------------------------------------------------------- 申请

def application_info(application, batches, *, include_result=False):
    data = {
        "id": application.id,
        "label": application.label,
        "status": application.status,
        "incumbent_weight": application.incumbent_weight,
        "candidate_weight": application.candidate_weight,
        "outcome": application.outcome,
        "created_at": application.created_at,
        "completed_at": application.completed_at,
        "withdrawn_at": application.withdrawn_at,
        "selection": application.selection,
        "batches": [_batch_info(batch) for batch in batches],
    }
    if include_result and application.status == STATUS_COMPLETED:
        data["decision"] = application.decision
    else:
        data["decision"] = None
    return data


def _batch_info(batch):
    return {
        "batch_id": batch.batch_id,
        "pieces": len(batch.pieces),
        "status": batch.status,
        "unveiled_at": batch.unveiled_at,
    }


def _batches_of(session, application_id):
    return list(session.scalars(
        select(TierBatch).where(TierBatch.application_id == application_id)
        .order_by(TierBatch.id)))


def list_applications(session, actor):
    statement = select(TierApplication).order_by(TierApplication.id.desc()).limit(100)
    if actor.role == Role.VIEWER:
        statement = statement.where(TierApplication.status == STATUS_COMPLETED)
    return [application_info(app, _batches_of(session, app.id), include_result=True)
            for app in session.scalars(statement)]


def get_application(session, application_id, actor=None):
    application = session.get(TierApplication, application_id)
    if application is None:
        raise LookupError("找不到换档申请")
    if actor is not None and actor.role == Role.VIEWER and application.status != STATUS_COMPLETED:
        raise LookupError("找不到可查看的换档申请")
    return application, _batches_of(session, application_id)


def create_application(session, payload, actor):
    try:
        batches = normalize_batches([item.model_dump() for item in payload.batches])
        candidates = payload.candidates
    except TierError as error:
        raise ValueError(str(error)) from error
    dataset = get_dataset(session, payload.dataset_id)

    with _LOCK:
        replay = _replay_existing(session, batches)
        if replay is not None:
            application, stored = replay
            return application_info(application, stored, include_result=True)

        try:
            reference = reference_from_dataset_rows(dataset.rows)
        except TierError as error:
            raise ValueError(str(error)) from error
        # 盲评批不进拟合：批号或首件记录号不得落在历史（train）样本里。
        try:
            validate_against_history(batches, reference)
        except TierError as error:
            raise ValueError(str(error)) from error

        incumbent = current_weight(session)
        incumbent_generation = current_generation(session)
        selection = select_candidate(reference, incumbent, candidates)
        candidate_weight = selection.selected

        created_at = utc_stamp()
        application = TierApplication(
            label=payload.label, status=STATUS_OPEN,
            incumbent_weight=incumbent, candidate_weight=candidate_weight,
            incumbent_generation=incumbent_generation,
            selection=selection.as_dict(), reference=reference,
            reference_checksum=_checksum(reference),
            created_by=actor.id, created_at=created_at)
        session.add(application)
        session.flush()

        for batch in batches:
            scores = predict_both(reference, batch["pieces"], incumbent, candidate_weight)
            session.add(TierBatch(
                application_id=application.id, batch_id=batch["batch_id"],
                fingerprint=batch_fingerprint(batch["pieces"]),
                status="registered", pieces=batch["pieces"], scores=scores,
                active_key=batch["batch_id"]))
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            replay = _replay_existing(session, batches)
            if replay is not None:
                application, stored = replay
                return application_info(application, stored, include_result=True)
            raise HTTPException(409, "申请的盲评批与另一份申请重叠，只放一份整组开评。")
        return application_info(application, _batches_of(session, application.id),
                                include_result=True)


def _replay_existing(session, batches):
    """同一份整组申请重复提交：按批号认出原申请，返回原两档，不重新选档。"""
    requested = {batch["batch_id"]: batch for batch in batches}
    rows = list(session.scalars(
        select(TierBatch).where(TierBatch.batch_id.in_(list(requested)))
        .where(TierBatch.active_key.is_not(None)).order_by(TierBatch.id)))
    if not rows:
        return None
    occupied = {row.batch_id: row for row in rows}
    application_ids = {row.application_id for row in rows}
    if len(application_ids) == 1:
        application = session.get(TierApplication, next(iter(application_ids)))
        stored = _batches_of(session, application.id)
        if application.status != STATUS_CANCELLED and {row.batch_id for row in stored} == set(requested):
            for row in stored:
                if row.status != BATCH_WITHDRAWN and \
                        row.fingerprint != batch_fingerprint(requested[row.batch_id]["pieces"]):
                    raise HTTPException(409, f"盲评批 {row.batch_id} 的内容与已开评的申请不一致。")
            return application, stored
    names = "、".join(sorted(occupied))
    raise HTTPException(409, f"盲评批 {names} 已在另一份申请中开评，只放一份整组开评。")


# ---------------------------------------------------------------------- 揭盲

def unveil(session, application_id, batch_id, labels, actor=None):
    with _LOCK:
        application, batches = get_application(session, application_id)
        if application.status == STATUS_CANCELLED:
            raise HTTPException(409, "该申请已撤回，不能再揭盲。")
        if application.status == STATUS_COMPLETED:
            raise HTTPException(409, "该申请已算齐并给出结论。")
        batch = next((item for item in batches if item.batch_id == batch_id), None)
        if batch is None:
            raise LookupError("找不到该申请下的盲评批")
        try:
            normalized = normalize_labels(labels, batch.pieces)
        except TierError as error:
            raise ValueError(str(error)) from error
        if batch.status == BATCH_UNVEILED:
            if batch.labels != normalized:
                raise HTTPException(409, "该批已揭盲，标签与本次提交不一致。")
            return application_info(application, batches, include_result=True)

        batch.labels = normalized
        batch.status = BATCH_UNVEILED
        batch.unveiled_at = utc_stamp()

        stored = _batches_of(session, application.id)
        if any(item.status != BATCH_UNVEILED for item in stored):
            session.commit()
            return application_info(application, stored, include_result=True)

        _finalize(session, application, stored, actor)
        session.commit()
        return application_info(application, _batches_of(session, application.id),
                                include_result=True)


def _finalize(session, application, batches, actor=None):
    """所有批都已揭盲后算齐逐批 Brier，并决定换档、保留或只留档。"""
    if any(batch.status != BATCH_UNVEILED for batch in batches):
        raise HTTPException(409, "尚有盲评批未揭盲，算齐后才出结果。")
    scored = [{"batch_id": batch.batch_id, "scores": batch.scores, "labels": batch.labels}
              for batch in batches]
    decision = score_batches(scored)
    active_weight = current_weight(session)
    active_generation = current_generation(session)
    archived = (active_weight != application.incumbent_weight
                or active_generation != (application.incumbent_generation or 0))
    if archived:
        outcome = OUTCOME_ARCHIVED
    elif decision.should_switch:
        outcome = OUTCOME_SWITCHED
        _set_weight(session, application.candidate_weight, actor)
    else:
        outcome = OUTCOME_KEPT
    application.outcome = outcome
    application.status = STATUS_COMPLETED
    application.completed_at = utc_stamp()
    application.decision = {
        **decision.as_dict(),
        "outcome": outcome,
        "incumbent_weight": application.incumbent_weight,
        "candidate_weight": application.candidate_weight,
        "active_weight_at_completion": active_weight,
        "batches": [item.as_dict() for item in decision.comparisons],
    }


# ---------------------------------------------------------------------- 撤回

def withdraw(session, application_id, actor):
    with _LOCK:
        application, batches = get_application(session, application_id)
        if application.status == STATUS_CANCELLED:
            return application_info(application, batches, include_result=True)
        unveiled = [batch.batch_id for batch in batches if batch.status == BATCH_UNVEILED]
        if unveiled:
            raise HTTPException(
                409, f"盲评批 {'、'.join(unveiled)} 已揭盲，整组归原申请，不能再撤回。")
        if application.status == STATUS_COMPLETED:
            raise HTTPException(409, "该申请已算齐并给出结论，不能撤回。")
        application.status = STATUS_CANCELLED
        application.withdrawn_at = utc_stamp()
        for batch in batches:
            batch.status = BATCH_WITHDRAWN
            batch.active_key = None
        session.commit()
        return application_info(application, _batches_of(session, application.id),
                                include_result=True)


# ---------------------------------------------------------------------- 导出

def export_table(session, application_id, key, actor):
    application, batches = get_application(session, application_id, actor)
    if application.status != STATUS_COMPLETED:
        raise HTTPException(409, "算齐出结果后才可导出")
    if key == "tier_batch_comparison":
        return _comparison_table(application)
    if key == "tier_candidates":
        return _candidate_table(application)
    raise LookupError("找不到结果表")


def _comparison_table(application):
    rows = application.decision["batches"] if application.decision else []
    labels = {
        "batch_id": "生产批次",
        "pieces": "揭盲件数",
        "reprints": "返印件数",
        "incumbent_brier": "现用档 Brier",
        "candidate_brier": "备选档 Brier",
        "delta": "备选减现用",
        "outcome": "逐批结果",
    }
    return {"key": "tier_batch_comparison", "title": "换档盲评逐批对照",
            "columns": list(labels), "labels": labels, "rows": rows}


def _candidate_table(application):
    labels = {"weight": "平滑档", "plate_brier": "历史折外印版 Brier", "selected": "入选备选"}
    rows = application.selection["ranking"]
    return {"key": "tier_candidates", "title": "备选档历史折外误差",
            "columns": list(labels), "labels": labels,
            "rows": [{"weight": row["weight"], "plate_brier": row["plate_brier"],
                      "selected": row["selected"]} for row in rows]}
