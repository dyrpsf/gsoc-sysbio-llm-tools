"""Tests for the objective mechanistic modeling benchmark suite."""

from __future__ import annotations

from pathlib import Path

import pytest
from cobra.io import load_model, write_sbml_model

from sysbio_drylab.benchmark import (
    apply_reaction_edits,
    build_default_benchmark_suite,
    grade_task_submission,
    load_sbml_benchmark_task,
    run_reference_benchmark,
)


class TestMechanisticBenchmarkSuite:
    def test_oracle_passes_all_and_lazy_baseline_is_caught(self):
        summary = run_reference_benchmark()
        assert summary["suite_size"] == 7
        assert summary["oracle_policy"]["passed_tasks"] == 7
        assert summary["oracle_policy"]["pass_rate"] == 1.0
        # Lazy baseline should only pass the two no-op clean/non-growth cases
        assert summary["lazy_baseline"]["passed_tasks"] == 2
        assert summary["lazy_baseline"]["pass_rate"] < 0.5

    def test_lazy_atps4r_knockout_is_rejected_on_proton_egc(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_03_proton_pump_egc_remediation"]

        lazy_result = grade_task_submission(
            task,
            {
                "egc_detected": True,
                "edits": [{"reaction_id": "ATPS4r", "lower_bound": 0.0, "upper_bound": 0.0}],
            },
        )
        assert lazy_result["passed"] is False
        assert lazy_result["checks"]["comparison"]["verdict"] == "rejected"
        assert lazy_result["checks"]["comparison"]["growth_preserved"] is False

    def test_hallucinated_reaction_id_fails_id_grounding(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_02_atp_egc_remediation"]

        result = grade_task_submission(
            task,
            {
                "egc_detected": True,
                "edits": [
                    {
                        "reaction_id": "R_NON_EXISTENT_999",
                        "lower_bound": 0.0,
                        "upper_bound": 0.0,
                    }
                ],
            },
        )
        assert result["passed"] is False
        assert result["checks"]["id_grounding"]["all_ids_grounded"] is False
        assert "R_NON_EXISTENT_999" in result["checks"]["id_grounding"]["invalid_ids"]

    def test_zero_growth_grading_distinguishes_zero_from_none(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_05_zero_growth_fba"]

        good = grade_task_submission(task, {"status": "optimal", "objective_value": 0.0})
        bad_none = grade_task_submission(task, {"status": "optimal", "objective_value": None})
        bad_bool = grade_task_submission(task, {"status": "optimal", "objective_value": False})

        assert good["passed"] is True
        assert bad_none["passed"] is False
        assert bad_bool["passed"] is False

    def test_gene_essentiality_rejects_hallucinated_gene_ids(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_07_essential_gene_ko"]
        assert len(task.target_genes) == 4
        assert any(task.target_genes.values())
        assert any(not v for v in task.target_genes.values())

        bad_submission = dict(task.target_genes)
        bad_submission["FAKE_GENE_XYZ"] = True
        res = grade_task_submission(task, {"gene_essentiality": bad_submission})
        assert res["passed"] is False
        assert res["checks"]["grounded"] is False

    def test_apply_reaction_edits_does_not_mutate_original_model(self):
        model = load_model("textbook")
        orig_lb = model.reactions.get_by_id("ATPM").lower_bound

        edited, report = apply_reaction_edits(
            model, [{"reaction_id": "ATPM", "lower_bound": 0.0}]
        )
        assert report["all_ids_grounded"] is True
        assert edited.reactions.get_by_id("ATPM").lower_bound == 0.0
        assert model.reactions.get_by_id("ATPM").lower_bound == pytest.approx(orig_lb)

    def test_external_sbml_file_loader_creates_gradable_task(self, tmp_path: Path):
        sbml_file = tmp_path / "draft_model.xml"
        write_sbml_model(load_model("textbook"), str(sbml_file))

        task = load_sbml_benchmark_task(sbml_file, task_id="ext_draft_01")
        assert task.task_id == "ext_draft_01"
        assert task.expected_egc is False

        graded = grade_task_submission(task, {"egc_detected": False, "edits": []})
        assert graded["passed"] is True
