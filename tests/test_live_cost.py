"""Cost receipts bind frozen inputs; inference failures never become zero cost."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from GUI import live_cost
from GUI.live_scores import study_scores
from tests import test_live_results as fixtures


class LiveCostTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.LiveResultsTests(methodName="test_score_table_requires_completed_workflow_and_matching_barrier")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.native_score_fixture()
        self.root, self.study, self.fold = self.fixture.root, self.fixture.study, self.fixture.fold

    def row(self, shot="shot1", total=3_000_000):
        return dict(shot_id=shot, benchmark="common_grid", requested_samples=4096,
            horizon_s=[-.2e-6, 1e-6], status="verified_covered_arithmetic_estimate",
            bitwise_replay=True, neural_supported_flops=2_000_000,
            native_circuit_basic_flops=1_000_000, carrier_core_basic_flops=0,
            solver_linear_algebra_estimated_flops=0, covered_arithmetic_estimate=total)

    def profile(self, rows=None):
        with patch("radiation_pinn.inference_cost.profile_pinn_fold", return_value=rows or [self.row()]):
            return live_cost.profile_study(self.root, "example")

    def cache(self):
        _, identity, _ = live_cost._identity(self.root, "example")
        return live_cost._cache(self.root, identity)

    def receipt(self):
        cache = self.cache()
        attempt = json.loads((cache / "current.json").read_text())["attempt"]
        return cache / attempt / "receipt.json"

    def test_missing_cache_is_read_only_and_unavailable(self):
        before = sorted(path.relative_to(self.root) for path in self.root.rglob("*"))
        result = live_cost.cost_snapshot(self.root, "example")
        self.assertEqual(result["cost_status"], "not_profiled")
        self.assertIsNone(result["rows"]["shot1"]["inference_mflop"])
        self.assertEqual(before, sorted(path.relative_to(self.root) for path in self.root.rglob("*")))

    def test_profile_reuses_canonical_counter_and_keeps_source_bytes(self):
        before = {p.relative_to(self.study): p.read_bytes() for p in self.study.rglob("*") if p.is_file()}
        with patch("radiation_pinn.inference_cost.profile_pinn_fold", return_value=[self.row()]) as profiler:
            result = live_cost.profile_study(self.root, "example")
        self.assertEqual(profiler.call_args.args[:3], (self.fold, "current_pinn", "example"))
        self.assertEqual(result["cost_status"], "completed")
        self.assertEqual(result["rows"]["shot1"]["inference_mflop"], 3.)
        self.assertEqual(result["cost_completed_rows"], 1)
        self.assertEqual(before, {p.relative_to(self.study): p.read_bytes() for p in self.study.rglob("*") if p.is_file()})
        score = study_scores(self.root, "example")
        self.assertEqual(score["rows"][0]["inference_mflop"], 3.)
        self.assertEqual(score["rows"][0]["metrics"]["first_event"]["r2"], -.5)

    def test_completed_cache_does_not_repeat_inference(self):
        self.profile()
        with patch("radiation_pinn.inference_cost.profile_pinn_fold", side_effect=AssertionError("Repeated inference")):
            self.assertEqual(live_cost.profile_study(self.root, "example")["cost_status"], "completed")

    def test_failed_profile_is_null_and_retry_preserves_failure_receipt(self):
        with patch("radiation_pinn.inference_cost.profile_pinn_fold", side_effect=ValueError("Replay differs")):
            first = live_cost.profile_study(self.root, "example")
        old_receipt = self.receipt()
        old_bytes = old_receipt.read_bytes()
        self.assertEqual(first["cost_status"], "failed")
        self.assertIsNone(first["rows"]["shot1"]["inference_mflop"])
        self.assertIn("Replay differs", first["rows"]["shot1"]["cost_error"])
        self.assertEqual(self.profile()["cost_status"], "completed")
        self.assertNotEqual(old_receipt, self.receipt())
        self.assertEqual(old_receipt.read_bytes(), old_bytes)

    def test_invalid_counts_and_wrong_scope_are_not_displayed(self):
        cases = [dict(covered_arithmetic_estimate=-1), dict(covered_arithmetic_estimate=0),
                 dict(covered_arithmetic_estimate=float("nan")), dict(requested_samples=200),
                 dict(bitwise_replay=False), dict(shot_id="shot2")]
        for changes in cases:
            with self.subTest(changes=changes):
                result = self.profile([{**self.row(), **changes}])
                self.assertEqual(result["cost_status"], "failed")
                self.assertIsNone(result["rows"]["shot1"]["inference_mflop"])

    def test_changed_config_or_freeze_cannot_reuse_receipt(self):
        self.profile()
        config = self.study / "study_config.json"
        config.write_text(config.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "prediction barrier"):
            live_cost.cost_snapshot(self.root, "example")

    def test_changed_frozen_artifact_invalidates_cached_cost(self):
        self.profile()
        (self.fold / "checkpoint.pt").write_bytes(b"changed")
        result = live_cost.cost_snapshot(self.root, "example")
        self.assertEqual(result["cost_status"], "failed")
        self.assertIsNone(result["rows"]["shot1"]["inference_mflop"])
        self.assertIn("Frozen artifact changed", result["rows"]["shot1"]["cost_error"])

    def test_changed_receipt_number_does_not_replace_profiler_output(self):
        self.profile()
        path = self.receipt()
        receipt = json.loads(path.read_text())
        receipt["rows"]["shot1"].update(covered_arithmetic_estimate=4_000_000, neural_supported_flops=3_000_000)
        path.write_text(json.dumps(receipt))
        result = live_cost.cost_snapshot(self.root, "example")
        self.assertEqual(result["cost_status"], "failed")
        self.assertIsNone(result["rows"]["shot1"]["inference_mflop"])

    def test_dead_profiler_is_reported_failed(self):
        self.profile()
        path = self.receipt()
        record = json.loads(path.read_text())
        record.update(status="profiling", rows={}, pid=999999999, process_token="not-a-real-process")
        path.write_text(json.dumps(record))
        result = live_cost.cost_snapshot(self.root, "example")
        self.assertEqual(result["cost_status"], "failed")
        self.assertIn("stopped", result["cost_error"])

    def test_source_or_runtime_identity_change_selects_a_fresh_cache(self):
        self.profile()
        runtime = live_cost._runtime()
        runtime["python"] = "different-runtime"
        with patch("GUI.live_cost._runtime", return_value=runtime):
            result = live_cost.cost_snapshot(self.root, "example")
        self.assertEqual(result["cost_status"], "not_profiled")

    def test_cache_symlink_is_rejected(self):
        cache = self.cache()
        cache.parent.mkdir(parents=True)
        cache.symlink_to(self.study, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Linked"):
            live_cost.cost_snapshot(self.root, "example")


if __name__ == "__main__":
    unittest.main()
