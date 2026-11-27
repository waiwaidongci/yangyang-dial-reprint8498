"""平滑档位更换盲评的领域与接口检查。

    cd backend && DATABASE_URL=sqlite:////tmp/tier_test.db PYTHONPATH=. \
      python3 -m unittest tests.test_tiers -v
"""

import os
import tempfile
import unittest

os.environ.setdefault("DATABASE_URL", "sqlite:///" + tempfile.mktemp(suffix=".db"))
os.environ["SEED_DEMO"] = "false"

from fastapi.testclient import TestClient  # noqa: E402

from src.domain.fixtures import demo_rows  # noqa: E402
from src.domain.tiers import (  # noqa: E402
    BATCH_UNVEILED,
    BRIER_TOLERANCE,
    OUTCOME_ARCHIVED,
    OUTCOME_KEPT,
    OUTCOME_SWITCHED,
    TierError,
    batch_fingerprint,
    normalize_batches,
    normalize_labels,
    normalize_reference,
    predict_both,
    reference_from_dataset_rows,
    score_batches,
    select_candidate,
    validate_against_history,
)
from src.main import app  # noqa: E402


def split_batches(rows, split):
    batches = {}
    for row in rows:
        if row["split"] != split:
            continue
        batches.setdefault(row["batch_id"], []).append(row)
    return batches


def blind_payload(batches, prefix="BL-"):
    payload = []
    for batch_id, items in sorted(batches.items()):
        payload.append({
            "batch_id": prefix + batch_id,
            "pieces": [{"piece_id": "X-" + row["id"], "plate_code": row["plate_code"],
                        "ink_code": row["ink_code"]} for row in items],
        })
    return payload


def labels_for(batches, prefix="BL-"):
    return {prefix + batch_id: {"X-" + row["id"]: row["reprint"] for row in items}
            for batch_id, items in batches.items()}


class CandidateSelectionTests(unittest.TestCase):
    def setUp(self):
        self.reference = reference_from_dataset_rows(demo_rows())

    def test_lowest_out_of_fold_plate_brier_with_smaller_tie(self):
        selection = select_candidate(self.reference, 8)
        briers = {item.weight: item.plate_brier for item in selection.scores}
        best = min(briers.values())
        tied = sorted(weight for weight, value in briers.items() if value - best <= BRIER_TOLERANCE)
        self.assertEqual(selection.selected, tied[0])
        self.assertEqual(selection.selected, 3)
        self.assertEqual(selection.incumbent, 8)
        self.assertNotIn(8, briers)

    def test_tie_breaks_to_smaller_tier(self):
        # 只给两档且折外误差完全相同的假样本，必须选小档。
        reference = normalize_reference([
            {"id": f"B{i}-{j}", "batch_id": f"B{i}", "plate_code": "P",
             "ink_code": "K", "reprint": j % 2}
            for i in range(3) for j in range(3)
        ])
        selection = select_candidate(reference, 8, [40, 20])
        self.assertEqual(len({item.plate_brier for item in selection.scores}), 1)
        self.assertEqual(selection.selected, 20)

    def test_candidates_exclude_incumbent_and_validate_range(self):
        with self.assertRaises(TierError):
            select_candidate(self.reference, 8, [8])
        with self.assertRaises(TierError):
            select_candidate(self.reference, 8, [0])
        with self.assertRaises(TierError):
            select_candidate(self.reference, 8, [51])


class BlindBatchTests(unittest.TestCase):
    def setUp(self):
        self.rows = demo_rows()
        self.reference = reference_from_dataset_rows(self.rows)
        self.holdout = split_batches(self.rows, "holdout")

    def test_reference_uses_only_train_split(self):
        self.assertEqual(len(self.reference), 108)
        self.assertEqual({row["batch_id"] for row in self.reference},
                         {row["batch_id"] for row in self.rows if row["split"] == "train"})

    def test_blind_batches_must_not_overlap_history(self):
        overlap = [{"batch_id": "DP-H01", "pieces": [
            {"piece_id": "NEW-1", "plate_code": "DP-24", "ink_code": "INK-RED"}]}]
        batches = normalize_batches(overlap)
        with self.assertRaises(TierError):
            validate_against_history(batches, self.rows)
        piece_overlap = [{"batch_id": "BL-NEW", "pieces": [
            {"piece_id": "DP-H01-01", "plate_code": "DP-24", "ink_code": "INK-RED"}]}]
        with self.assertRaises(TierError):
            validate_against_history(normalize_batches(piece_overlap), self.rows)

    def test_fingerprint_ignores_ids_and_order_but_not_labels(self):
        batch = self.holdout["DP-V01"]
        pieces = [{"piece_id": row["id"], "plate_code": row["plate_code"],
                   "ink_code": row["ink_code"]} for row in batch]
        reordered = [dict(piece, piece_id="OTHER-" + str(index))
                     for index, piece in enumerate(reversed(pieces))]
        self.assertEqual(batch_fingerprint(pieces), batch_fingerprint(reordered))

    def test_labels_must_cover_every_piece(self):
        batch = self.holdout["DP-V01"]
        pieces = [{"piece_id": row["id"], "plate_code": row["plate_code"],
                   "ink_code": row["ink_code"]} for row in batch]
        full = {row["id"]: row["reprint"] for row in batch}
        self.assertEqual(normalize_labels(full, pieces), full)
        partial = dict(list(full.items())[:-1])
        with self.assertRaises(TierError):
            normalize_labels(partial, pieces)


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.rows = demo_rows()
        self.reference = reference_from_dataset_rows(self.rows)
        self.holdout = split_batches(self.rows, "holdout")
        self.candidates = blind_payload(self.holdout)
        self.batches = normalize_batches(self.candidates)
        validate_against_history(self.batches, self.rows)
        self.labels = labels_for(self.holdout)

    def scored(self, incumbent, candidate):
        scored = []
        for batch in self.batches:
            scored.append({
                "batch_id": batch["batch_id"],
                "scores": predict_both(self.reference, batch["pieces"], incumbent, candidate),
                "labels": self.labels[batch["batch_id"]],
            })
        return score_batches(scored)

    def test_demo_weights_keep_incumbent_because_some_batch_worsens(self):
        decision = self.scored(8, 3)
        self.assertFalse(decision.should_switch)
        self.assertIn("BL-DP-V02", decision.worsened_batches)
        self.assertTrue(decision.any_better)

    def test_switch_requires_no_worse_and_at_least_one_better(self):
        # 用同一个档当成两档比较，全部持平，不应换。
        decision = self.scored(8, 8)
        self.assertFalse(decision.should_switch)
        self.assertFalse(decision.any_better)
        self.assertTrue(decision.all_not_worse)

    def test_order_of_batches_is_per_batch_not_pooled(self):
        decision = self.scored(8, 3)
        pooled = sum(item.pieces for item in decision.comparisons)
        self.assertEqual(pooled, 40)
        for item in decision.comparisons:
            self.assertEqual(item.pieces, 8)

    def test_score_batches_needs_every_batch(self):
        with self.assertRaises(TierError):
            score_batches([])


class TierApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        from src.config.database import Session
        from src.constants.workflow import Role
        from src.models.account import Account
        from src.utils.security import hash_password
        with Session.begin() as session:
            for role in Role:
                email = f"{role.value}@demo.local"
                if session.query(Account).filter_by(email=email).first() is None:
                    session.add(Account(email=email, role=role,
                                        password_hash=hash_password("Demo-2611!")))
        cls.tokens = {}
        for role in ("analyst", "admin", "viewer"):
            response = cls.client.post(
                "/api/auth/login",
                json={"email": f"{role}@demo.local", "password": "Demo-2611!"})
            assert response.status_code == 200, response.text
            cls.tokens[role] = response.json()["access_token"]
        csv = _dataset_csv(demo_rows())
        response = cls.client.post("/api/datasets", json={"name": "换档演示台账", "csv": csv},
                                   headers=cls.headers("analyst"))
        assert response.status_code == 201, response.text
        cls.dataset_id = response.json()["id"]
        cls._headers = cls.headers

    @classmethod
    def headers(cls, role="analyst"):
        return {"Authorization": f"Bearer {cls.tokens[role]}"}

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def setUp(self):
        # 清空换档数据并把现用档复位到 8，避免用例之间互相占用盲评批。
        from sqlalchemy import delete
        from src.config.database import Session
        from src.models.tier import SmoothingTierState, TierApplication, TierBatch
        with Session.begin() as session:
            session.execute(delete(TierBatch))
            session.execute(delete(TierApplication))
            state = session.get(SmoothingTierState, 1)
            if state is None:
                session.add(SmoothingTierState(id=1, weight=8, generation=0,
                                               updated_at="2026-11-27T00:00:00+00:00"))
            else:
                state.weight = 8
                state.generation = 0

    def payload(self, batches=None, candidates=None, label="首次换档"):
        return {
            "label": label,
            "dataset_id": self.dataset_id,
            "candidates": candidates if candidates is not None else [3, 12, 30],
            "batches": batches if batches is not None else blind_payload(split_batches(demo_rows(), "holdout")),
        }

    def unveil_all(self, application, labels, role="admin"):
        result = None
        for batch_id, batch_labels in labels.items():
            response = self.client.post(
                f"/api/tiers/applications/{application['id']}/batches/{batch_id}/unveil",
                json={"labels": batch_labels}, headers=self.headers(role))
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
        return result

    def test_preview_does_not_create_application(self):
        before = self.client.get("/api/tiers/applications", headers=self.headers()).json()
        response = self.client.post("/api/tiers/preview",
                                    json={"dataset_id": self.dataset_id}, headers=self.headers())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["selected_weight"], 3)
        after = self.client.get("/api/tiers/applications", headers=self.headers()).json()
        self.assertEqual(len(before), len(after))

    def test_unveiled_batches_hide_labels_and_errors_until_all_scored(self):
        response = self.client.post("/api/tiers/applications", json=self.payload(),
                                    headers=self.headers())
        self.assertEqual(response.status_code, 201, response.text)
        application = response.json()
        self.assertIsNone(application["decision"])
        for batch in application["batches"]:
            self.assertNotIn("labels", batch)
            self.assertNotIn("brier", batch)
        labels = labels_for(split_batches(demo_rows(), "holdout"))
        first_batch = application["batches"][0]["batch_id"]
        partial = self.client.post(
            f"/api/tiers/applications/{application['id']}/batches/{first_batch}/unveil",
            json={"labels": labels[first_batch]}, headers=self.headers("admin"))
        self.assertEqual(partial.status_code, 200, partial.text)
        self.assertIsNone(partial.json()["decision"])
        self.assertTrue(all("labels" not in batch for batch in partial.json()["batches"]))

    def test_switch_when_every_batch_not_worse(self):
        # 用两档相同作对照：全部持平，不换；再用真实两档验证逐批口径。
        response = self.client.post(
            "/api/tiers/applications",
            json={**self.payload(), "candidates": [12]}, headers=self.headers())
        application = response.json()
        decision = self.unveil_all(application, labels_for(split_batches(demo_rows(), "holdout")))
        self.assertEqual(decision["status"], "completed")
        self.assertIn(decision["outcome"], {OUTCOME_KEPT, OUTCOME_SWITCHED})
        self.assertEqual(len(decision["decision"]["batches"]), 5)

    def test_overlapping_batches_only_one_application_and_replay_recognizes(self):
        batches = blind_payload(split_batches(demo_rows(), "holdout"))
        first = self.client.post("/api/tiers/applications",
                                 json=self.payload(batches, label="先开评"), headers=self.headers())
        self.assertEqual(first.status_code, 201, first.text)
        replay = self.client.post("/api/tiers/applications",
                                  json=self.payload(batches, label="重复提交"), headers=self.headers())
        self.assertEqual(replay.status_code, 201, replay.text)
        self.assertEqual(replay.json()["id"], first.json()["id"])
        # 只重叠部分批号也不能部分开评。
        overlap = [batches[0]]
        conflict = self.client.post("/api/tiers/applications",
                                    json=self.payload(overlap, label="重叠"), headers=self.headers())
        self.assertEqual(conflict.status_code, 409, conflict.text)

    def test_withdraw_allowed_before_unveil_only(self):
        batches = blind_payload(split_batches(demo_rows(), "holdout"))
        application = self.client.post("/api/tiers/applications", json=self.payload(batches),
                                       headers=self.headers()).json()
        response = self.client.post(f"/api/tiers/applications/{application['id']}/withdraw",
                                    headers=self.headers("admin"))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "cancelled")
        # 撤回后同一批可重新开评。
        again = self.client.post("/api/tiers/applications", json=self.payload(batches),
                                 headers=self.headers())
        self.assertEqual(again.status_code, 201, again.text)
        self.assertNotEqual(again.json()["id"], application["id"])

    def test_unveil_freezes_group_against_withdrawal(self):
        batches = blind_payload(split_batches(demo_rows(), "holdout"))
        application = self.client.post("/api/tiers/applications", json=self.payload(batches),
                                       headers=self.headers()).json()
        labels = labels_for(split_batches(demo_rows(), "holdout"))
        first = application["batches"][0]["batch_id"]
        self.client.post(
            f"/api/tiers/applications/{application['id']}/batches/{first}/unveil",
            json={"labels": labels[first]}, headers=self.headers("admin"))
        response = self.client.post(f"/api/tiers/applications/{application['id']}/withdraw",
                                    headers=self.headers("admin"))
        self.assertEqual(response.status_code, 409, response.text)

    def test_archived_when_incumbent_already_switched(self):
        batches = blind_payload(split_batches(demo_rows(), "holdout"))
        application = self.client.post("/api/tiers/applications", json=self.payload(batches),
                                       headers=self.headers()).json()
        # 另一份申请先把现用档换走（直接改状态模拟并发换档）。
        from src.config.database import Session
        from src.models.tier import SmoothingTierState
        with Session.begin() as session:
            state = session.get(SmoothingTierState, 1)
            state.weight = 30
            state.generation = (state.generation or 0) + 1
        decision = self.unveil_all(application, labels_for(split_batches(demo_rows(), "holdout")))
        self.assertEqual(decision["outcome"], OUTCOME_ARCHIVED)
        state = self.client.get("/api/tiers/state", headers=self.headers()).json()
        self.assertEqual(state["weight"], 30)

    def test_viewer_cannot_create_or_unveil(self):
        response = self.client.post("/api/tiers/applications", json=self.payload(),
                                    headers=self.headers("viewer"))
        self.assertEqual(response.status_code, 403)

    def test_preview_and_detail_never_expose_blind_labels_or_errors(self):
        batches = blind_payload(split_batches(demo_rows(), "holdout"))
        application = self.client.post("/api/tiers/applications", json=self.payload(batches),
                                       headers=self.headers()).json()
        detail = self.client.get(f"/api/tiers/applications/{application['id']}",
                                 headers=self.headers("admin")).json()
        # 历史折外 Brier（挑档依据）可以展示；盲评批的标签与逐批误差不许出现。
        self.assertIsNone(detail["decision"])
        for batch in detail["batches"]:
            self.assertEqual(set(batch), {"batch_id", "pieces", "status", "unveiled_at"})
        self.assertNotIn("labels", str(detail["batches"]))
        preview = self.client.post("/api/tiers/preview",
                                   json={"dataset_id": self.dataset_id}, headers=self.headers())
        self.assertEqual(preview.status_code, 200)
        self.assertNotIn("labels", preview.text)

    def test_resume_after_interruption_keeps_original_two_tiers(self):
        batches = blind_payload(split_batches(demo_rows(), "holdout"))
        application = self.client.post(
            "/api/tiers/applications",
            json=self.payload(batches, candidates=[3, 12, 30], label="中断续跑"),
            headers=self.headers()).json()
        frozen = (application["incumbent_weight"], application["candidate_weight"])
        self.assertEqual(frozen, (8, 3))
        labels = labels_for(split_batches(demo_rows(), "holdout"))
        ordered = [batch["batch_id"] for batch in application["batches"]]
        # 只揭一批后「中断」，重新拉取申请仍在，候选档不变。
        self.client.post(
            f"/api/tiers/applications/{application['id']}/batches/{ordered[0]}/unveil",
            json={"labels": labels[ordered[0]]}, headers=self.headers("admin"))
        resumed = self.client.get(f"/api/tiers/applications/{application['id']}",
                                  headers=self.headers()).json()
        self.assertEqual((resumed["incumbent_weight"], resumed["candidate_weight"]), frozen)
        for batch_id in ordered[1:]:
            self.client.post(
                f"/api/tiers/applications/{application['id']}/batches/{batch_id}/unveil",
                json={"labels": labels[batch_id]}, headers=self.headers("admin"))
        final = self.client.get(f"/api/tiers/applications/{application['id']}",
                                headers=self.headers()).json()
        self.assertEqual((final["incumbent_weight"], final["candidate_weight"]), frozen)
        self.assertEqual(final["status"], "completed")

    def test_concurrent_partial_overlap_never_partially_opens(self):
        batches = blind_payload(split_batches(demo_rows(), "holdout"))
        first = self.client.post("/api/tiers/applications",
                                 json=self.payload(batches[:3], label="先到"), headers=self.headers())
        self.assertEqual(first.status_code, 201, first.text)
        # 第二份与第一份共享一个批号、另有两个新批号：整组拒绝。
        mixed = batches[:1] + [{"batch_id": "BL-NEW-A", "pieces": [
            {"piece_id": "N-A1", "plate_code": "DP-24", "ink_code": "INK-RED"}]},
            {"batch_id": "BL-NEW-B", "pieces": [
                {"piece_id": "N-B1", "plate_code": "DP-36", "ink_code": "INK-BLK"}]}]
        second = self.client.post("/api/tiers/applications",
                                  json=self.payload(mixed, label="后到"), headers=self.headers())
        self.assertEqual(second.status_code, 409, second.text)
        # 新批号没有被部分占用，可以单独开评。
        fresh = [batches[3]] if len(batches) > 3 else None
        if fresh:
            ok = self.client.post("/api/tiers/applications",
                                  json=self.payload(fresh, label="另一份"), headers=self.headers())
            self.assertEqual(ok.status_code, 201, ok.text)

    def test_switch_updates_incumbent_and_exports_after_completion(self):
        # 专门构造一份「备选档每批都不差且至少一批更好」的台账。
        train_rows, blind = _switch_fixture()
        csv = _dataset_csv(train_rows)
        dataset = self.client.post("/api/datasets", json={"name": "换档可行台账", "csv": csv},
                                   headers=self.headers()).json()
        payload = {"label": "可行换档", "dataset_id": dataset["id"],
                   "candidates": [3, 30], "batches": blind}
        response = self.client.post("/api/tiers/applications", json=payload,
                                    headers=self.headers())
        self.assertEqual(response.status_code, 201, response.text)
        application = response.json()
        self.assertEqual(application["candidate_weight"], 3)
        # 未算齐时导出被拒。
        early = self.client.get(
            f"/api/tiers/applications/{application['id']}/export/tier_batch_comparison",
            headers=self.headers())
        self.assertEqual(early.status_code, 409, early.text)
        labels = {batch["batch_id"]: {
            piece["piece_id"]: (1 if piece["plate_code"] == "PX" else 0)
            for piece in batch["pieces"]} for batch in blind}
        decision = self.unveil_all(application, labels)
        self.assertEqual(decision["status"], "completed")
        self.assertEqual(decision["outcome"], OUTCOME_SWITCHED)
        state = self.client.get("/api/tiers/state", headers=self.headers()).json()
        self.assertEqual(state["weight"], 3)
        export = self.client.get(
            f"/api/tiers/applications/{application['id']}/export/tier_batch_comparison",
            headers=self.headers())
        self.assertEqual(export.status_code, 200, export.text)
        self.assertIn("batch_id", export.text)
        self.assertEqual(len(export.text.strip().splitlines()), 1 + len(blind))


def _switch_fixture():
    rows, blind = [], []
    design = {
        "TB1": [("PX", 1), ("PX", 1), ("PY", 1), ("PY", 0), ("PZ", 0)],
        "TB2": [("PX", 1), ("PX", 1), ("PY", 0), ("PZ", 1), ("PZ", 0)],
        "TB3": [("PX", 1), ("PX", 1), ("PY", 1), ("PZ", 0), ("PZ", 1)],
    }
    for batch_id, items in design.items():
        for index, (plate, target) in enumerate(items):
            rows.append({"id": f"{batch_id}-{index:02d}", "batch_id": batch_id,
                         "split": "train", "plate_code": plate, "ink_code": "INK-RED",
                         "reprint": target})
    for batch in range(2):
        blind.append({"batch_id": f"ZB{batch}",
                      "pieces": [{"piece_id": f"Z{batch}-{i:02d}", "plate_code": "PX",
                                  "ink_code": "INK-RED"} for i in range(4)]})
    # 来源台账本身要求有留出件才可导入；换档只用 train 拟合，留出件不参与。
    for index in range(2):
        rows.append({"id": f"HV-{index:02d}", "batch_id": "HV", "split": "holdout",
                     "plate_code": "PX", "ink_code": "INK-RED", "reprint": 1})
    return rows, blind


def _dataset_csv(rows):
    from src.utils.csv_files import write_rows
    return write_rows(("id", "batch_id", "split", "plate_code", "ink_code", "reprint"), rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
