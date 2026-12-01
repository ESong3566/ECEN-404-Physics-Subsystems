"""Cost attachment must preserve accuracy and bind the exact held-out capsule."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from radiation_pinn import inference_cost as counter
from radiation_pinn import pipeline
from radiation_pinn.data import Shot
from radiation_pinn.pipeline import PROJECT_ROOT, sha256
from validation.fitting.bank_cost import KIND, _write, attach_costs, select_jobs, validate_receipt, verify_model_links
from validation.fitting.learnability_curve import learned_state_hash


class BankCostTests(unittest.TestCase):
    def setUp(self):
        scratch = PROJECT_ROOT / "results/_checks/test_bank_cost"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.study = self.root / "results/bank"
        self.capsule = self.study / "groups/synthetic/folds/family001/predictions/case001"
        self.capsule.mkdir(parents=True)
        (self.capsule / "checkpoint.pt").write_bytes(b"checkpoint fixture")
        (self.capsule / "frozen.json").write_text("{}")
        self.metrics = dict(status="completed", datasets=[dict(id="bank200_synthetic", rows=[
            dict(shot_id="case001", metrics={"first_event": {"nrmse_pct": 10.4, "r2": .88}},
                measured={"time_s": [0., 1.], "voltage_v": [0., -1.]},
                prediction={"time_s": [0., 1.], "voltage_v": [0., -.9]},
                provenance={"checkpoint_path": (self.capsule / "checkpoint.pt").relative_to(self.root).as_posix()})])])
        self.job = select_jobs(self.metrics, self.study, root=self.root, check=True)[0]
        self.receipt = self.make_receipt(self.job)

    @staticmethod
    def make_receipt(job):
        rows = []
        for benchmark in ("saved_grid", "common_grid"):
            rows.append(dict(group=job["group"], shot_id=job["shot_id"], source_study=job["source_study"],
                benchmark=benchmark, policy_id=counter.POLICY_ID, status="verified_covered_arithmetic_estimate",
                bitwise_replay=True, original_source_current_and_baseline_bitwise=True, completed_updates=25,
                requested_grid=counter.array_identity(counter.COMMON_GRID), requested_samples=4096,
                horizon_s=[-.2e-6, 1e-6], neural_supported_flops=40, native_circuit_basic_flops=50,
                carrier_core_basic_flops=0, solver_linear_algebra_estimated_flops=0,
                covered_arithmetic_estimate=90, provenance=dict(checkpoint_sha256=job["checkpoint_sha256"],
                    freeze_sha256=job["freeze_sha256"], fold=job["capsule"])))
        return dict(kind=KIND, job=job, declaration_sha256="declaration", rows=rows)

    def test_cost_attachment_preserves_all_accuracy_and_waveform_values(self):
        before = deepcopy(self.metrics)
        result = attach_costs(self.metrics, [self.receipt], cost_study="cost", source_study="bank")
        self.assertEqual(self.metrics, before)
        old = before["datasets"][0]["rows"][0]
        new = result["datasets"][0]["rows"][0]
        for key in ("metrics", "measured", "prediction", "provenance"):
            self.assertEqual(new[key], old[key])
        self.assertEqual(new["computation_cost"]["estimated_flops"], 90)
        self.assertEqual(new["computation_cost"]["saved_grid"]["benchmark"], "saved_grid")
        self.assertEqual(result["datasets"][0]["computation_cost_summary"]["mean"], 90)

    def test_checkpoint_case_mismatch_or_escape_rejected(self):
        for relative in ("results/other/checkpoint.pt", "results/bank/../other/case001/checkpoint.pt"):
            changed = deepcopy(self.metrics)
            changed["datasets"][0]["rows"][0]["provenance"]["checkpoint_path"] = relative
            with self.assertRaises(ValueError):
                select_jobs(changed, self.study, root=self.root, check=True)
        changed = deepcopy(self.metrics)
        changed["datasets"][0]["rows"][0]["shot_id"] = "case002"
        with self.assertRaises(ValueError):
            select_jobs(changed, self.study, root=self.root, check=True)

    def test_incomplete_or_duplicate_cases_cannot_be_full_publication(self):
        with self.assertRaises(ValueError):
            select_jobs(self.metrics, self.study, root=self.root)
        changed = deepcopy(self.metrics)
        changed["datasets"][0]["rows"] *= 2
        with self.assertRaises(ValueError):
            select_jobs(changed, self.study, root=self.root, check=True)
        with self.assertRaises(ValueError):
            select_jobs(self.metrics, self.study, root=self.root, limit=1)

    def test_valid_receipt_requires_saved_and_common_bitwise_replay(self):
        self.assertEqual(len(validate_receipt(self.receipt, self.job, "declaration")), 2)
        for field, value in (("bitwise_replay", False), ("requested_samples", 128),
                             ("covered_arithmetic_estimate", 0), ("horizon_s", [0., 12e-6])):
            changed = deepcopy(self.receipt)
            changed["rows"][1][field] = value
            with self.assertRaises(ValueError):
                validate_receipt(changed, self.job, "declaration")
        with self.assertRaises(ValueError):
            validate_receipt(self.receipt, self.job, "changed source declaration")

    def test_budget_and_checkpoint_binding_cannot_be_reused(self):
        changed = deepcopy(self.receipt)
        changed["rows"][0]["provenance"]["checkpoint_sha256"] = "other"
        with self.assertRaises(ValueError):
            validate_receipt(changed, self.job, "declaration")
        job = {**self.job, "expected_updates": 25}
        changed = self.make_receipt(job)
        changed["rows"][1]["completed_updates"] = 1000
        with self.assertRaises(ValueError):
            validate_receipt(changed, job, "declaration")

    def test_cost_cannot_attach_to_another_checkpoint_with_same_case_name(self):
        changed = deepcopy(self.metrics)
        changed["datasets"][0]["rows"][0]["provenance"]["checkpoint_path"] = "results/other/case001/checkpoint.pt"
        with self.assertRaises(ValueError):
            attach_costs(changed, [self.receipt], cost_study="cost", source_study="bank")
        with self.assertRaises(ValueError):
            attach_costs(self.metrics, [self.receipt, self.receipt], cost_study="cost", source_study="bank")

    def test_missing_cost_is_unavailable_in_check_and_rejected_in_final(self):
        with self.assertRaises(ValueError):
            attach_costs(self.metrics, [], cost_study="cost", source_study="bank")
        result = attach_costs(self.metrics, [], cost_study="cost", source_study="bank", partial=True)
        self.assertIsNone(result["datasets"][0]["rows"][0]["computation_cost"]["estimated_flops"])
        self.assertEqual(result["cost_status"], "partial_development_check")


class ParentLinkTests(unittest.TestCase):
    def setUp(self):
        scratch = PROJECT_ROOT / "results/_checks/test_bank_cost"
        scratch.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.study = self.root / "results/bank"
        folder = self.study / "groups/synthetic/folds/family001"
        self.parent_path = folder / "model/checkpoint.pt"
        self.case_path = folder / "predictions/case001/checkpoint.pt"
        self.parent_path.parent.mkdir(parents=True)
        self.case_path.parent.mkdir(parents=True)
        shot = Shot("case001", "SMAJ400A", self.root / "unopened.csv", "time", "voltage",
                    1e10, 40e-9, 0., 81.3)
        conditions = pipeline.known_shot(shot)
        self.parent = dict(format_version=1, model_state={"weight": torch.ones(1)}, completed_epochs=25,
            training_shots=["training"], run_config={"epochs": 25}, heldout_conditions=conditions)
        pipeline.save_checkpoint(self.parent_path, self.parent)
        self.case = deepcopy(self.parent)
        self.case.update(radiation_profiles={"case001": {"known_input": 1}}, input_capsule=dict(
            parent_checkpoint_sha256=sha256(self.parent_path),
            learned_state_sha256=learned_state_hash(self.parent), trained_again=False))
        pipeline.save_checkpoint(self.case_path, self.case)
        job = dict(group="synthetic", fold_id="family001", train_ids=["training"], test_ids=["case001"])
        _write(folder / "job_freeze.json", dict(model_checkpoint_sha256=sha256(self.parent_path),
            predictions={"case001": {"path": self.case_path.parent.relative_to(self.root).as_posix()}}))
        _write(self.study / "inputs.json", dict(shots={"case001": shot.to_dict()},
            profiles={"case001": {"known_input": 1}}))
        self.document = dict(protocol=dict(epochs=25, run_config={"epochs": 25}), jobs=[job])
        freeze = dict(completed_epochs=25, training_shots=["training"],
                      heldout_id="case001", prediction_inputs=conditions)
        # Native file integrity is already covered by the shared native tests;
        # these checks isolate the additional parent-to-case scientific links.
        mock = patch.object(pipeline, "verify_native_frozen", return_value=freeze)
        mock.start()
        self.addCleanup(mock.stop)

    def test_parent_and_case_link_audit_is_read_only(self):
        before = (sha256(self.parent_path), sha256(self.case_path))
        result = verify_model_links(self.study, self.document, root=self.root)
        self.assertEqual(result["parent_models"], 1)
        self.assertEqual(result["prediction_capsules"], 1)
        self.assertEqual(before, (sha256(self.parent_path), sha256(self.case_path)))

    def test_changed_parent_or_declared_budget_is_rejected(self):
        document = deepcopy(self.document)
        document["protocol"]["epochs"] = 24
        with self.assertRaisesRegex(ValueError, "Parent budget"):
            verify_model_links(self.study, document, root=self.root)
        self.parent["model_state"]["weight"] += 1
        pipeline.save_checkpoint(self.parent_path, self.parent)
        with self.assertRaisesRegex(ValueError, "Parent model changed"):
            verify_model_links(self.study, self.document, root=self.root)

    def test_changed_case_weights_parent_link_or_inputs_are_rejected(self):
        for change in ("weight", "parent", "profile", "budget"):
            case = deepcopy(self.case)
            if change == "weight":
                case["model_state"]["weight"] += 1
            elif change == "parent":
                case["input_capsule"]["parent_checkpoint_sha256"] = "another model"
            elif change == "profile":
                case["radiation_profiles"]["case001"]["known_input"] = 2
            else:
                case["completed_epochs"] = 24
            pipeline.save_checkpoint(self.case_path, case)
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_model_links(self.study, self.document, root=self.root)


if __name__ == "__main__":
    unittest.main()
