import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from GUI.live_results import comparison, list_studies, read_csv, read_json, study_summary, study_path
from GUI.live_scores import study_scores


class LiveResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.study = self.root / "results" / "example"
        self.fold = self.study / "folds" / "shot1"
        self.fold.mkdir(parents=True)
        self.write("study_config.json", dict(run_config=dict(epochs=1, target_mode="voltage", circuit_mode="report-node", model=dict(hidden=8, depth=2)),
            known_shots=[dict(shot_id="shot1", diode="SMAJ400A", load_ohm=50, bias_v=0), dict(shot_id="shot2")],
            requested_fold_ids=["shot1"], created_at_utc="2026-11-11T12:00:00Z"), self.study)
        self.score = dict(shot_id="shot1", requested=True, status="prediction_frozen", xyce_status="skipped",
            xyce_nrmse="", xyce_first_pulse_nrmse_pct="", xyce_full_prediction_support=False,
            surrogate_voltage_nrmse=.25, surrogate_first_pulse_nrmse_pct="", surrogate_full_prediction_support=True)
        self.table("loocv_summary.csv", [self.score], self.study)
        self.table("comparison.csv", [dict(physical_time_s=t, measured_voltage_V=v) for t, v in [(-1e-8,0),(0,-1),(1e-8,0)]])
        np.savez(self.fold/"prediction.npz", time_s=[-1e-8,0,1e-8], voltage_v=[0,-.75,0], current_a=[0,.01,0])
        (self.fold/"checkpoint.pt").write_bytes(b"not deserialized by the viewer")
        self.write("metrics.json", {"response_file_sha256_after_freeze": "example-response"})
        self.write("xyce_status.json", {"status": "skipped"})
        self.freeze()

    def freeze(self, family="current_pinn"):
        identity = (dict(kind="early_pinn_prediction_freeze", target_id="shot1", prediction_ids=["shot1"])
                    if family == "early_pinn" else
                    dict(heldout_id="shot1", status="prediction_frozen_before_heldout_response_access"))
        self.write("frozen.json", {**identity, "training_shots": ["shot2"], "files": {
            n: hashlib.sha256((self.fold/n).read_bytes()).hexdigest() for n in ("checkpoint.pt", "prediction.npz")}})

    def completed_xyce(self):
        for name in ("3Diodes.lib", "circuit.cir", "pulse.txt", "pulse.metadata.json"):
            (self.fold/name).write_text("fixture replay input")
        self.table("simulation.csv", [{"TIME":0,"V(TRIG)":0},{"TIME":1,"V(TRIG)":1}])
        receipt = dict(status="completed", output_sha256=hashlib.sha256((self.fold/"simulation.csv").read_bytes()).hexdigest(),
                       input_sha256={n: hashlib.sha256((self.fold/n).read_bytes()).hexdigest()
                                     for n in ("3Diodes.lib", "circuit.cir", "pulse.txt", "pulse.metadata.json")})
        self.write("xyce_status.json", receipt)
        self.table("loocv_summary.csv", [{**self.score, "xyce_status":"completed", "xyce_nrmse":.3,
                                         "xyce_first_pulse_nrmse_pct":31, "xyce_full_prediction_support":True}], self.study)
        return receipt

    def write(self, name, value, base=None):
        (base or self.fold).joinpath(name).write_text(json.dumps(value))

    def table(self, name, rows, base=None):
        with (base or self.fold).joinpath(name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_native_only_is_explicit_and_read_only(self):
        self.write("first_pulse_metrics.json", {"xyce": None, "surrogate": {
            "window": {"valid": True, "onset_s": 0, "end_s": 1e-8}}})
        before = {p: p.read_bytes() for p in self.study.rglob("*") if p.is_file()}
        summary = study_summary(self.root, "example")
        self.assertEqual(summary["summary"]["backend"], "native")
        self.assertEqual(summary["summary"]["full"]["mean"], 25)
        self.assertEqual(summary["created_at_utc"], "2026-11-11T12:00:00Z")
        self.assertEqual(summary["cohort_size"], 2)
        self.assertIsNone(summary["summary"]["pulse"]["mean"])
        result = comparison(self.root, ["example"], "shot1")
        self.assertEqual(result["series"][0]["backend"], "native")
        self.assertLess(result["series"][0]["time_s"][0], 0)
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["pulse_window"], {"start_s": 0, "end_s": 1e-8})
        self.assertEqual(before, {p: p.read_bytes() for p in self.study.rglob("*") if p.is_file()})

    def test_changed_prediction_is_unavailable_before_response_read(self):
        (self.fold/"prediction.npz").write_bytes(b"changed")
        (self.fold/"comparison.csv").unlink()
        result = comparison(self.root, ["example"], "shot1")
        self.assertEqual(result["series"], [])
        self.assertIsNone(result["measured"])
        self.assertIn("Frozen artifact changed", result["warnings"][0])

    def test_missing_score_does_not_open_heldout_plot(self):
        (self.study/"loocv_summary.csv").unlink()
        result = comparison(self.root, ["example"], "shot1")
        self.assertIsNone(result["measured"])
        self.assertEqual(result["series"], [])

    def test_native_comparison_does_not_read_archived_external_outputs(self):
        self.write("xyce_status.json", {"status": "completed", "output_sha256": "wrong"})
        self.table("simulation.csv", [{"TIME":0,"V(TRIG)":0},{"TIME":1,"V(TRIG)":1}])
        result = comparison(self.root, ["example"], "shot1")
        self.assertEqual(result["series"][0]["backend"], "native")
        self.assertEqual(result["series"][0]["metrics"]["full"]["nrmse_pct"], 25)

    def test_native_freeze_requires_prediction_and_circuit_identity_without_receipts(self):
        (self.fold / "xyce_status.json").unlink()
        frozen = json.loads((self.fold / "frozen.json").read_text())
        frozen.update(kind="native_circuit_prediction_freeze", prediction_backend="native")
        for name in ("prediction.csv", "circuit_model.json", "3Diodes.lib"):
            (self.fold / name).write_text("frozen native fixture")
            frozen["files"][name] = hashlib.sha256((self.fold / name).read_bytes()).hexdigest()
        self.write("frozen.json", frozen)
        self.assertEqual(comparison(self.root, ["example"], "shot1")["series"][0]["backend"], "native")
        del frozen["files"]["circuit_model.json"]
        self.write("frozen.json", frozen)
        with patch("GUI.live_results.read_csv", wraps=read_csv) as reads:
            result = comparison(self.root, ["example"], "shot1")
        self.assertIsNone(result["measured"])
        self.assertFalse(any(call.args[1] == "comparison.csv" for call in reads.call_args_list))

    def test_current_scores_require_full_support_and_completed_status(self):
        valid = {**self.score, "xyce_status":"completed", "xyce_nrmse":.3,
                 "xyce_first_pulse_nrmse_pct":31, "xyce_full_prediction_support":True}
        cases = [(dict(surrogate_full_prediction_support=False), 0, 1),
                 (dict(surrogate_full_prediction_support=""), 0, 1),
                 (dict(xyce_full_prediction_support=False), 1, 0),
                 (dict(xyce_full_prediction_support=""), 1, 0),
                 (dict(xyce_status="failed"), 1, 0),
                 (dict(status="training"), 0, 0),
                 (dict(requested=False), 0, 0)]
        for changes, native_count, xyce_count in cases:
            with self.subTest(changes=changes):
                self.table("loocv_summary.csv", [{**valid, **changes}], self.study)
                result = study_summary(self.root, "example")
                self.assertEqual(result["native_summary"]["full"]["count"], native_count)
                self.assertNotIn("xyce_summary", result)
                self.assertEqual(result["complete"], bool(native_count))

    def test_new_native_job_reads_saved_first_response_without_live_scoring(self):
        config = json.loads((self.study / "study_config.json").read_text())
        self.write("study_config.json", {**config, "prediction_backend": "native"}, self.study)
        frozen = json.loads((self.fold / "frozen.json").read_text())
        frozen.update(kind="native_circuit_prediction_freeze", prediction_backend="native")
        for name in ("prediction.csv", "circuit_model.json", "3Diodes.lib"):
            (self.fold / name).write_text("native fixture")
            frozen["files"][name] = hashlib.sha256((self.fold / name).read_bytes()).hexdigest()
        self.write("frozen.json", frozen)
        event = dict(policy_id="complete-pulse-or-onset-200ns-v1", window_source="complete_first_pulse",
                     window_s=[-1e-8, 1e-8], nrmse_pct=25., status="ok")
        self.write("metrics.json", {"shot_id": "shot1", "response_file_sha256_after_freeze": "example-response",
                                    "native": {"first_event": event}})
        with patch("GUI.comparison_metrics.metric_bundle", side_effect=AssertionError("Live scoring")):
            result = comparison(self.root, ["example"], "shot1")
            summary = study_summary(self.root, "example")
        self.assertEqual(result["series"][0]["metrics"]["first_event"], event)
        self.assertEqual(summary["native_summary"]["first_event"]["mean"], 25.)
        self.assertEqual(summary["native_summary"]["first_event"]["window_counts"],
                         dict(complete_first_pulse=1, declared_step_fallback=0, unavailable=0, expected=1))
        self.write("metrics.json", {"shot_id": "shot2", "native": {"first_event": event}})
        self.assertEqual(study_summary(self.root, "example")["native_summary"]["first_event"]["count"], 0)

    def native_score_fixture(self):
        config = json.loads((self.study / "study_config.json").read_text())
        self.write("study_config.json", {**config, "prediction_backend": "native"}, self.study)
        frozen = json.loads((self.fold / "frozen.json").read_text())
        frozen.update(kind="native_circuit_prediction_freeze", prediction_backend="native")
        for name in ("prediction.csv", "circuit_model.json", "3Diodes.lib"):
            (self.fold / name).write_text("frozen native score fixture")
            frozen["files"][name] = hashlib.sha256((self.fold / name).read_bytes()).hexdigest()
        self.write("frozen.json", frozen)
        event = dict(policy_id="complete-pulse-or-onset-200ns-v1", window_source="complete_first_pulse",
                     window_s=[-1e-8, 1e-8], nrmse_pct=25., r2=-.5, peak_error_pct=2.,
                     rms_error_pct=3., phase_lag_ns=None, metric_status={"phase_lag_ns": "no_onset"}, status="ok")
        self.write("metrics.json", dict(shot_id="shot1", prediction_backend="native",
            evaluated_after_prediction_freeze=True, training_shots=["shot2"],
            native={"first_event": event, "full_record": {"nrmse_pct": 25.},
                    "complete_first_pulse": {"nrmse_pct": 25.}}))
        self.write("summary.json", dict(status="completed", prediction_backend="native",
                                       folds=[{"shot_id": "shot1"}]), self.study)
        identities = {"study_config.json": hashlib.sha256((self.study / "study_config.json").read_bytes()).hexdigest()}
        identities.update({"folds/shot1/" + name: hashlib.sha256((self.fold / name).read_bytes()).hexdigest()
                           for name in (*frozen["files"], "frozen.json")})
        self.write("prediction_barrier.json", dict(status="all_requested_predictions_frozen_before_heldout_scoring",
                                                   files=identities), self.study)
        return event

    def test_score_table_ignores_large_or_missing_plot_arrays_and_keeps_nulls(self):
        event = self.native_score_fixture()
        comparison_path = self.fold / "comparison.csv"
        with comparison_path.open("wb") as stream:
            stream.truncate(100_000_001)  # Over the unchanged waveform-reader limit.
        for missing in (False, True):
            if missing:
                comparison_path.unlink()
            with self.subTest(missing_plot=missing), patch("GUI.live_results.read_csv", side_effect=AssertionError("CSV read")), patch("GUI.live_results.np.load", side_effect=AssertionError("Waveform load")):
                result = study_scores(self.root, "example")
            self.assertTrue(result["complete"])
            self.assertTrue(result["workflow_complete"])
            self.assertEqual(result["available_rows"], 1)
            self.assertEqual(result["rows"][0]["metrics"]["first_event"], event)
            self.assertEqual(result["cost_status"], "not_profiled")
            self.assertNotIn("measured", result["rows"][0])

    def test_score_table_rejects_tampering_before_reading_scored_response_metadata(self):
        self.native_score_fixture()
        (self.fold / "prediction.npz").write_bytes(b"tampered")
        with patch("GUI.live_scores.read_json", wraps=read_json) as reads:
            result = study_scores(self.root, "example")
        self.assertTrue(result["workflow_complete"])
        self.assertFalse(result["complete"])
        self.assertEqual(result["available_rows"], 0)
        self.assertIn("Frozen artifact changed", result["rows"][0]["error"])
        self.assertEqual(result["rows"][0]["metrics"], {})
        self.assertFalse(any(call.args[1] == "metrics.json" for call in reads.call_args_list))

    def test_score_table_requires_completed_workflow_and_matching_barrier(self):
        self.native_score_fixture()
        self.write("summary.json", {"status": "training"}, self.study)
        with self.assertRaisesRegex(ValueError, "complete requested fold set"):
            study_scores(self.root, "example")
        self.native_score_fixture()
        barrier = json.loads((self.study / "prediction_barrier.json").read_text())
        barrier["files"]["study_config.json"] = "changed"
        self.write("prediction_barrier.json", barrier, self.study)
        with self.assertRaisesRegex(ValueError, "matching prediction barrier"):
            study_scores(self.root, "example")
        with self.assertRaises(ValueError):
            study_scores(self.root, "../data")

    def test_declared_native_study_cannot_use_archived_freeze_contract(self):
        original = json.loads((self.study / "study_config.json").read_text())
        self.table("metrics.csv", [dict(shot_id="shot1", backend="native",
            full_record_nrmse_pct=25, pulse_nrmse_pct="")], self.study)
        for family in ("current_pinn", "early_pinn"):
            self.write("study_config.json", {**original, "model_family": family,
                "prediction_backend": "native"}, self.study)
            # The legacy two-file receipt deliberately omits native kind/backend.
            self.freeze(family)
            with self.subTest(family=family), patch("GUI.live_results.read_csv", wraps=read_csv) as reads:
                result = comparison(self.root, ["example"], "shot1")
                self.assertIsNone(result["measured"])
                self.assertEqual(result["series"], [])
                self.assertFalse(any(call.args[1] == "comparison.csv" for call in reads.call_args_list))

    def test_missing_support_cannot_open_measured_arrays(self):
        row = {k:v for k,v in self.score.items() if k != "surrogate_full_prediction_support"}
        self.table("loocv_summary.csv", [row], self.study)
        with patch("GUI.live_results.read_csv", wraps=read_csv) as reads:
            result = comparison(self.root, ["example"], "shot1")
        self.assertIsNone(result["measured"])
        self.assertEqual(result["series"], [])
        self.assertFalse(any(call.args[1] == "comparison.csv" for call in reads.call_args_list))

    def test_freeze_identity_and_exact_training_cohort_precede_response_access(self):
        for family in ("current_pinn", "early_pinn"):
            config = dict(model_family=family, config=dict(epochs=1, target_mode="voltage", circuit_mode="report-node"),
                          shots=[dict(shot_id="shot1"),dict(shot_id="shot2")], requested_fold_ids=["shot1"])
            self.write("study_config.json", config, self.study)
            self.table("metrics.csv", [dict(shot_id="shot1",backend="native",full_record_nrmse_pct=25,pulse_nrmse_pct="")], self.study)
            target_key = "target_id" if family == "early_pinn" else "heldout_id"
            cases = [{target_key:"shot2"}, {"training_shots":["shot1"]}, {"training_shots":[]},
                     {"training_shots":["shot2","shot3"]}, {"training_shots":["shot2","shot2"]}]
            if family == "early_pinn":
                cases.append({"prediction_ids":["shot1","shot2"]})
            for changes in cases:
                with self.subTest(family=family, changes=changes):
                    self.freeze(family)
                    frozen = json.loads((self.fold/"frozen.json").read_text())
                    self.write("frozen.json", {**frozen, **changes})
                    with patch("GUI.live_results.read_csv", wraps=read_csv) as reads:
                        result = comparison(self.root, ["example"], "shot1")
                    self.assertIsNone(result["measured"])
                    self.assertEqual(result["series"], [])
                    self.assertFalse(any(call.args[1] == "comparison.csv" for call in reads.call_args_list))
            self.freeze(family)
            self.assertEqual(len(comparison(self.root, ["example"], "shot1")["series"]), 1)

    def test_saved_cohort_and_selection_must_be_unambiguous(self):
        original = json.loads((self.study/"study_config.json").read_text())
        for changes in ({"known_shots":[dict(shot_id="shot1"),dict(shot_id="shot1")]},
                        {"known_shots":[dict(shot_id="shot1"),dict(shot_id="invalid")]},
                        {"requested_fold_ids":["shot1","shot1"]}, {"requested_fold_ids":["shot3"]},
                        {"requested_fold_ids":[]}):
            with self.subTest(changes=changes):
                self.write("study_config.json", {**original, **changes}, self.study)
                with self.assertRaises(ValueError):
                    study_summary(self.root, "example")

    def test_malformed_metadata_is_unavailable(self):
        self.write("frozen.json", [])
        result = comparison(self.root, ["example"], "shot1")
        self.assertIsNone(result["measured"])
        self.assertIn("JSON object", result["warnings"][0])
        self.write("study_config.json", [], self.study)
        self.assertEqual(list_studies(self.root), [])

    def test_archived_external_receipts_do_not_determine_native_availability(self):
        valid = self.completed_xyce()
        for missing in (None, *valid["input_sha256"]):
            with self.subTest(missing=missing):
                receipt = {**valid, "input_sha256": {k:v for k,v in valid["input_sha256"].items() if k != missing}}
                if missing is None:
                    receipt.pop("input_sha256")
                self.write("xyce_status.json", receipt)
                result = comparison(self.root, ["example"], "shot1")
                self.assertEqual(result["series"][0]["backend"], "native")
                self.assertEqual(result["warnings"], [])

    def test_every_legacy_frozen_artifact_is_still_verified_for_native_view(self):
        self.completed_xyce()
        frozen = json.loads((self.fold/"frozen.json").read_text())
        frozen["files"]["pulse.txt"] = hashlib.sha256((self.fold/"pulse.txt").read_bytes()).hexdigest()
        self.write("frozen.json", frozen)
        result = comparison(self.root, ["example"], "shot1")
        self.assertEqual(result["series"][0]["backend"], "native")
        self.assertEqual(result["series"][0]["metrics"]["full"]["nrmse_pct"], 25)
        (self.fold/"pulse.txt").write_text("changed replay current")
        result = comparison(self.root, ["example"], "shot1")
        self.assertEqual(result["series"], [])
        self.assertIn("Frozen artifact changed", result["warnings"][-1])

    def test_traversal_and_linked_folds_rejected(self):
        for name in ("../data", "/tmp", "x/y", "x\\y"):
            with self.assertRaises(ValueError):
                study_path(self.root, name)
        original = self.fold.with_name("saved")
        self.fold.rename(original)
        self.fold.symlink_to(original, target_is_directory=True)
        result = comparison(self.root, ["example"], "shot1")
        self.assertEqual(result["series"], [])
        self.assertIn("Linked", result["warnings"][0])

    def test_early_family_and_no_backend_mixing(self):
        self.write("study_config.json", dict(model_family="early_pinn", config=dict(epochs=300,hidden=96,depth=4),
            shots=[dict(shot_id="shot1"),dict(shot_id="shot2")], fold_ids=["shot1","shot2"]), self.study)
        self.table("metrics.csv", [dict(shot_id="shot1",backend="xyce",full_record_nrmse_pct=30,pulse_nrmse_pct=""),
                                   dict(shot_id="shot1",backend="native",full_record_nrmse_pct=29,pulse_nrmse_pct=""),
                                   dict(shot_id="shot2",backend="native",full_record_nrmse_pct=10,pulse_nrmse_pct=9)], self.study)
        result = study_summary(self.root, "example")
        self.assertEqual(result["summary"]["full"], dict(mean=19.5,count=2,expected=2))
        self.assertTrue(result["complete"])
        self.assertEqual(result["native_summary"]["full"]["mean"],19.5)
        self.assertEqual(list_studies(self.root)[0]["model_family"],"early_pinn")


if __name__ == "__main__":
    unittest.main()
