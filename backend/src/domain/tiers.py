"""平滑档位更换盲评的纯领域规则。

返印组想把平滑权重从现用档换成另一档。规则分成三段：

* **挑备选档**：在历史首件上按生产批次逐批留出，只用印版编码的折外 Brier 误差
  给每个备选档打分，取误差最低的一档；误差同分取较小的档。
* **逐批比误差**：现用档与备选档在同一组尚未揭盲的盲评批上分别给每件打分，等
  揭盲后按批算 Brier。只有每一批都不变差、且至少一批严格变好，才换档。
* **盲评批不进拟合**：两档的分数只用历史批拟合；盲评批的标签在揭盲前不参与任何
  计算，接口在结果算齐之前也不返回标签或误差。

本模块只依赖标准库与既有编码代码，便于脚本独立复算。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from math import fsum
from typing import Any, Iterable, Mapping, Sequence

from .encoding import fit_history, grouped_out_of_fold
from .records import CODE
from .settings import SETTINGS

SMOOTHING = next(item for item in SETTINGS if item["key"] == "smoothing")
TIER_MIN = int(SMOOTHING["min"])
TIER_MAX = int(SMOOTHING["max"])
DEFAULT_TIER = int(SMOOTHING["default"])

# 印版是唯一用于挑档和逐批比较的编码字段。
SCORE_FIELD = "plate_code"
SCORE_LABEL = "印版编码"

# Brier 差值在此容差内视为持平：既不算变差，也不算变好。
BRIER_TOLERANCE = 1e-12

MAX_BATCHES = 200
MAX_PIECES = 5000

STATUS_OPEN = "open"
STATUS_COMPLETED = "completed"
STATUS_CANCELLED = "cancelled"

BATCH_REGISTERED = "registered"
BATCH_UNVEILED = "unveiled"
BATCH_WITHDRAWN = "withdrawn"

OUTCOME_SWITCHED = "switched"
OUTCOME_KEPT = "kept"
OUTCOME_ARCHIVED = "archived_incumbent_changed"


class TierError(ValueError):
    """平滑档位盲评中可预期的业务错误。"""


def validate_weight(value: Any, label: str = "平滑档") -> int:
    """把档位归一为 1～50 的整数。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TierError(f"{label}须为 {TIER_MIN} 至 {TIER_MAX} 之间的整数。")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise TierError(f"{label}须为 {TIER_MIN} 至 {TIER_MAX} 之间的整数。")
        value = int(value)
    if not TIER_MIN <= value <= TIER_MAX:
        raise TierError(f"{label}须为 {TIER_MIN} 至 {TIER_MAX} 之间的整数。")
    return int(value)


def normalize_candidates(candidates: Iterable[Any] | None, incumbent: int) -> list[int]:
    """归一备选档：去重、校验范围，并剔除与现用档相同的一档。"""
    if candidates is None:
        return [weight for weight in range(TIER_MIN, TIER_MAX + 1) if weight != incumbent]
    seen: list[int] = []
    for item in candidates:
        weight = validate_weight(item, "备选档")
        if weight not in seen:
            seen.append(weight)
    remaining = [weight for weight in seen if weight != incumbent]
    if not remaining:
        raise TierError("备选档至少需要一个与现用档不同的档位。")
    return remaining


def plate_brier(rows: Sequence[Mapping], weight: float) -> float:
    """历史折外印版 Brier：逐批留出后的平均平方误差。"""
    if not rows:
        raise TierError("历史拟合样本为空，无法计算折外误差。")
    history = fit_history(list(rows))
    encoded = grouped_out_of_fold(list(rows), history, weight)
    return fsum(
        (row.encodings[SCORE_FIELD].rate - row.record["reprint"]) ** 2 for row in encoded
    ) / len(encoded)


@dataclass(frozen=True)
class CandidateScore:
    weight: int
    plate_brier: float
    selected: bool = False

    def as_dict(self) -> dict:
        return {
            "weight": self.weight,
            "plate_brier": round(self.plate_brier, 6),
            "selected": self.selected,
        }


@dataclass(frozen=True)
class CandidateSelection:
    incumbent: int
    selected: int
    scores: tuple[CandidateScore, ...]

    def as_dict(self) -> dict:
        return {
            "incumbent_weight": self.incumbent,
            "selected_weight": self.selected,
            "score_field": SCORE_FIELD,
            "score_label": SCORE_LABEL,
            "tie_rule": "误差同分取较小的档",
            "ranking": [score.as_dict() for score in self.scores],
        }


def select_candidate(rows: Sequence[Mapping], incumbent: int,
                     candidates: Iterable[Any] | None = None) -> CandidateSelection:
    """按历史折外印版 Brier 挑选误差最低的备选档，同分取小档。"""
    incumbent = validate_weight(incumbent, "现用档")
    weights = normalize_candidates(candidates, incumbent)
    raw = [(weight, plate_brier(rows, weight)) for weight in weights]
    best = min(value for _, value in raw)
    selected = min(weight for weight, value in raw if value - best <= BRIER_TOLERANCE)
    scores = tuple(
        CandidateScore(weight=weight, plate_brier=value, selected=(weight == selected))
        for weight, value in sorted(raw, key=lambda item: (item[1], item[0]))
    )
    return CandidateSelection(incumbent=incumbent, selected=selected, scores=scores)


def normalize_piece(raw: Mapping, line: int) -> dict:
    """归一一条盲评首件：记录号、印版、油墨，标签不在此出现。"""
    if not isinstance(raw, Mapping):
        raise TierError(f"第 {line} 条首件须为对象。")
    piece_id = _text(raw, ("piece_id", "id", "record_id", "piece"), "首件记录号", line)
    plate = _text(raw, ("plate_code", "plate", "plate_id"), "印版编号", line)
    ink = _text(raw, ("ink_code", "ink", "ink_id"), "油墨编号", line)
    return {"piece_id": piece_id, "plate_code": plate, "ink_code": ink}


def _text(raw: Mapping, keys: Sequence[str], label: str, line: int) -> str:
    value = None
    for key in keys:
        if raw.get(key) is not None:
            value = raw[key]
            break
    if not isinstance(value, str):
        raise TierError(f"第 {line} 条的{label}须填写文本。")
    value = value.strip()
    if not CODE.fullmatch(value):
        raise TierError(f"第 {line} 条的{label}须为 1 至 64 位编号，以英文字母或数字开头。")
    return value


def normalize_pieces(raw_pieces: Iterable[Mapping]) -> list[dict]:
    if not isinstance(raw_pieces, (list, tuple)):
        raise TierError("盲评批须以首件清单提供。")
    pieces = [normalize_piece(raw, line) for line, raw in enumerate(raw_pieces, start=1)]
    if not pieces:
        raise TierError("盲评批至少需要一条首件。")
    if len(pieces) > MAX_PIECES:
        raise TierError(f"单个盲评批最多 {MAX_PIECES} 条首件。")
    seen = set()
    for piece in pieces:
        if piece["piece_id"] in seen:
            raise TierError(f"盲评批内首件记录号 {piece['piece_id']} 重复。")
        seen.add(piece["piece_id"])
    return pieces


def normalize_batches(raw_batches: Iterable[Mapping]) -> list[dict]:
    """归一申请携带的整组盲评批，批号与首件记录号在组内唯一。"""
    if not isinstance(raw_batches, (list, tuple)):
        raise TierError("盲评批须以清单提供。")
    if len(raw_batches) > MAX_BATCHES:
        raise TierError(f"单个申请最多 {MAX_BATCHES} 个盲评批。")
    batches = []
    batch_ids = set()
    piece_ids = set()
    for line, raw in enumerate(raw_batches, start=1):
        if not isinstance(raw, Mapping):
            raise TierError(f"第 {line} 个盲评批须为对象。")
        batch_id = _batch_id(raw, line)
        if batch_id in batch_ids:
            raise TierError(f"申请内生产批次 {batch_id} 重复。")
        batch_ids.add(batch_id)
        raw_pieces = raw.get("pieces", raw.get("rows", raw.get("items")))
        pieces = normalize_pieces(raw_pieces if raw_pieces is not None else [])
        for piece in pieces:
            if piece["piece_id"] in piece_ids:
                raise TierError(f"首件记录号 {piece['piece_id']} 在同一申请内重复。")
            piece_ids.add(piece["piece_id"])
        batches.append({"batch_id": batch_id, "pieces": pieces})
    return batches


def _batch_id(raw: Mapping, line: int) -> str:
    value = None
    for key in ("batch_id", "batch", "lot_id", "lot"):
        if raw.get(key) is not None:
            value = raw[key]
            break
    if not isinstance(value, str):
        raise TierError(f"第 {line} 个盲评批须填写生产批次。")
    value = value.strip()
    if not CODE.fullmatch(value):
        raise TierError(f"第 {line} 个盲评批的生产批次须为 1 至 64 位编号。")
    return value


def batch_fingerprint(pieces: Sequence[Mapping]) -> str:
    """批号脱敏指纹：只看印版与油墨的多重集合，忽略记录号与顺序。

    同一批内容换一个批号重传会得到同一指纹，因此不能重复占用；
    标签不参与指纹，揭盲前后指纹保持不变。
    """
    canonical = json.dumps(
        sorted((str(piece["plate_code"]), str(piece["ink_code"])) for piece in pieces),
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_reference(rows: Iterable[Mapping]) -> list[dict]:
    """归一历史拟合样本：只含已确认返印的首件，覆盖至少 3 批、6 件。"""
    if not isinstance(rows, (list, tuple)):
        raise TierError("历史拟合样本须以清单提供。")
    normalized = []
    seen = set()
    for line, raw in enumerate(rows, start=1):
        if not isinstance(raw, Mapping):
            raise TierError(f"第 {line} 条历史首件须为对象。")
        piece_id = _text(raw, ("id", "piece_id", "record_id"), "首件记录号", line)
        if piece_id in seen:
            raise TierError(f"历史首件记录号 {piece_id} 重复。")
        seen.add(piece_id)
        batch_id = _text(raw, ("batch_id", "batch", "lot_id"), "生产批次", line)
        plate = _text(raw, ("plate_code", "plate", "plate_id"), "印版编号", line)
        ink = _text(raw, ("ink_code", "ink", "ink_id"), "油墨编号", line)
        value = raw.get("reprint", raw.get("label"))
        if isinstance(value, str):
            value = value.strip()
        if value in (0, 1) and not isinstance(value, bool):
            target = int(value)
        elif isinstance(value, str) and value in ("0", "1"):
            target = int(value)
        else:
            raise TierError(f"第 {line} 条的已确认返印须为 0 或 1。")
        normalized.append({"id": piece_id, "batch_id": batch_id, "plate_code": plate,
                           "ink_code": ink, "reprint": target})
    rows_count = len(normalized)
    batches = {row["batch_id"] for row in normalized}
    if rows_count < 6 or len(batches) < 3:
        raise TierError("历史拟合至少需要 6 条已确认记录，且覆盖至少 3 个生产批次。")
    return normalized


def reference_from_dataset_rows(rows: Iterable[Mapping]) -> list[dict]:
    """从来源台账取历史（train）首件，盲评批与留出批一律不进拟合。"""
    train = [row for row in rows if row.get("split") == "train"]
    return normalize_reference(train)


def history_index(rows: Sequence[Mapping]) -> tuple[set[str], set[str]]:
    """历史拟合批号与首件记录号；盲评批不得与之重叠，确保不进拟合。"""
    return ({row["batch_id"] for row in rows}, {row["id"] for row in rows})


def validate_against_history(batches: Sequence[Mapping],
                             train_rows: Sequence[Mapping]) -> None:
    train_batches, train_ids = history_index(train_rows)
    for batch in batches:
        if batch["batch_id"] in train_batches:
            raise TierError(
                f"盲评批 {batch['batch_id']} 与历史拟合批次同名，盲评批不得进入拟合。")
        overlap = [piece["piece_id"] for piece in batch["pieces"] if piece["piece_id"] in train_ids]
        if overlap:
            raise TierError(
                f"盲评批 {batch['batch_id']} 的首件 {overlap[0]} 已在历史拟合样本中。"
                "盲评批不得进入拟合。")


def predict(rows: Sequence[Mapping], pieces: Sequence[Mapping], weight: float) -> dict[str, float]:
    """只用历史行拟合后给盲评首件打印版分。"""
    if not rows:
        raise TierError("历史拟合样本为空，无法给盲评批打分。")
    history = fit_history(list(rows))
    scores = {}
    for piece in pieces:
        encoded = history.transform(
            {"plate_code": piece["plate_code"], "ink_code": piece["ink_code"]}, weight)
        scores[piece["piece_id"]] = encoded.encodings[SCORE_FIELD].rate
    return scores


def predict_both(rows: Sequence[Mapping], pieces: Sequence[Mapping],
                 incumbent: int, candidate: int) -> dict[str, dict[str, float]]:
    return {
        "incumbent": predict(rows, pieces, incumbent),
        "candidate": predict(rows, pieces, candidate),
    }


def normalize_labels(raw_labels: Any, pieces: Sequence[Mapping]) -> dict[str, int]:
    """揭盲标签须恰好覆盖本批全部首件，取值 0/1。"""
    if isinstance(raw_labels, Mapping):
        items = list(raw_labels.items())
    elif isinstance(raw_labels, (list, tuple)):
        items = []
        for line, item in enumerate(raw_labels, start=1):
            if not isinstance(item, Mapping):
                raise TierError(f"第 {line} 条揭盲标签须为对象。")
            piece_id = item.get("piece_id", item.get("id", item.get("record_id")))
            value = item.get("reprint", item.get("label", item.get("confirmed")))
            items.append((piece_id, value))
    else:
        raise TierError("揭盲须以首件记录号到 0/1 的映射或清单提供标签。")
    expected = {piece["piece_id"] for piece in pieces}
    labels: dict[str, int] = {}
    for piece_id, value in items:
        if not isinstance(piece_id, str) or piece_id.strip() not in expected:
            raise TierError(f"揭盲标签引用了本批之外的首件 {piece_id!r}。")
        piece_id = piece_id.strip()
        if piece_id in labels:
            raise TierError(f"首件 {piece_id} 的揭盲标签重复。")
        if isinstance(value, str):
            value = value.strip()
        if value in (0, 1) and not isinstance(value, bool):
            labels[piece_id] = int(value)
        elif isinstance(value, str) and value in ("0", "1"):
            labels[piece_id] = int(value)
        else:
            raise TierError(f"首件 {piece_id} 的已确认返印须为 0 或 1。")
    missing = sorted(expected - set(labels))
    if missing:
        raise TierError(f"揭盲须覆盖本批全部首件，尚缺 {missing[0]} 等 {len(missing)} 件。")
    return labels


def brier(scores: Mapping[str, float], labels: Mapping[str, int]) -> float:
    """按首件等权的平均平方误差。"""
    pairs = [(float(scores[piece_id]), int(label)) for piece_id, label in labels.items()]
    if not pairs:
        raise TierError("本批没有可评分的揭盲标签。")
    return fsum((score - label) ** 2 for score, label in pairs) / len(pairs)


@dataclass(frozen=True)
class BatchComparison:
    batch_id: str
    pieces: int
    reprints: int
    incumbent_brier: float
    candidate_brier: float

    @property
    def delta(self) -> float:
        return self.candidate_brier - self.incumbent_brier

    @property
    def improved(self) -> bool:
        return self.delta < -BRIER_TOLERANCE

    @property
    def worsened(self) -> bool:
        return self.delta > BRIER_TOLERANCE

    @property
    def outcome(self) -> str:
        if self.worsened:
            return "变差"
        if self.improved:
            return "变好"
        return "持平"

    def as_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "pieces": self.pieces,
            "reprints": self.reprints,
            "incumbent_brier": round(self.incumbent_brier, 6),
            "candidate_brier": round(self.candidate_brier, 6),
            "delta": round(self.delta, 6),
            "outcome": self.outcome,
        }


@dataclass(frozen=True)
class TierDecision:
    comparisons: tuple[BatchComparison, ...]
    all_not_worse: bool
    any_better: bool

    @property
    def should_switch(self) -> bool:
        return self.all_not_worse and self.any_better

    @property
    def worsened_batches(self) -> list[str]:
        return [item.batch_id for item in self.comparisons if item.worsened]

    @property
    def improved_batches(self) -> list[str]:
        return [item.batch_id for item in self.comparisons if item.improved]

    def reason(self) -> str:
        if self.worsened_batches:
            return "下列盲评批的备选档误差变差，保留现用档：" + "、".join(self.worsened_batches)
        if not self.any_better:
            return "各盲评批两档误差均持平，没有变好的批次，保留现用档。"
        return "各盲评批均不变差且至少一批变好，换用备选档。"

    def as_dict(self) -> dict:
        incumbent = (fsum(item.incumbent_brier for item in self.comparisons)
                      / len(self.comparisons)) if self.comparisons else None
        candidate = (fsum(item.candidate_brier for item in self.comparisons)
                     / len(self.comparisons)) if self.comparisons else None
        return {
            "all_not_worse": self.all_not_worse,
            "any_better": self.any_better,
            "should_switch": self.should_switch,
            "reason": self.reason(),
            "worsened_batches": self.worsened_batches,
            "improved_batches": self.improved_batches,
            "batch_mean_incumbent_brier": None if incumbent is None else round(incumbent, 6),
            "batch_mean_candidate_brier": None if candidate is None else round(candidate, 6),
        }


def compare_batches(comparisons: Sequence[BatchComparison]) -> TierDecision:
    if not comparisons:
        raise TierError("没有可比较的盲评批。")
    all_not_worse = not any(item.worsened for item in comparisons)
    any_better = any(item.improved for item in comparisons)
    return TierDecision(tuple(comparisons), all_not_worse, any_better)


def score_batches(scored: Sequence[Mapping]) -> TierDecision:
    """scored: [{batch_id, scores:{incumbent,candidate}, labels}]，逐批算 Brier。"""
    comparisons = []
    for item in scored:
        labels = item["labels"]
        incumbent = brier(item["scores"]["incumbent"], labels)
        candidate = brier(item["scores"]["candidate"], labels)
        comparisons.append(BatchComparison(
            batch_id=item["batch_id"], pieces=len(labels),
            reprints=sum(labels.values()),
            incumbent_brier=incumbent, candidate_brier=candidate))
    return compare_batches(comparisons)
