"""Tests for end-to-end SBML/JSON file remediation and compound draft benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

from cobra.io import load_model, read_sbml_model, write_sbml_model

from sysbio_drylab.benchmark import grade_task_submission
from sysbio_drylab.harness import ClosedLoopDryLabHarness
from sysbio_drylab.qc_feedback import run_model_qc
from sysbio_drylab.remediate import (
    _inject_compound_draft_defects,
    build_compound_draft_benchmark_suite,
    load_metabolic_model,
    main,
    remediate_sbml_file,
    save_metabolic_model,
)


class TestCompoundDraftRemediation:
    def test_compound_ecoli_core_draft_resolves_all_three_defects(self):
        tasks = {t.task_id: t for t in build_compound_draft_benchmark_suite()}
        task = tasks["draft_01_ecoli_core_compound"]

        harness = ClosedLoopDryLabHarness()
        res = harness.run(task.model, max_iterations=10)

        assert res["status"] == "remediated"
        assert res["egc_detected_initial"] is True
        assert res["egc_detected_final"] is False
        assert len(res["accepted_edits"]) == 3

        graded = grade_task_submission(
            task,
            {
                "egc_detected": res["egc_detected_initial"],
                "edits": res["accepted_edits"],
            },
        )
        assert graded["passed"] is True

    def test_compound_ijo1366_draft_resolves_shadowed_egcs_and_atpm(self):
        tasks = {t.task_id: t for t in build_compound_draft_benchmark_suite()}
        task = tasks["draft_02_ijo1366_compound"]

        harness = ClosedLoopDryLabHarness()
        res = harness.run(task.model, max_iterations=12)

        assert res["status"] == "remediated"
        assert res["egc_detected_initial"] is True
        assert res["egc_detected_final"] is False
        assert len(res["accepted_edits"]) == 3

        graded = grade_task_submission(
            task,
            {
                "egc_detected": res["egc_detected_initial"],
                "edits": res["accepted_edits"],
            },
        )
        assert graded["passed"] is True


class TestFileRemediationPipeline:
    def test_remediate_sbml_file_roundtrip_and_preserves_input(self, tmp_path: Path):
        corrupted = load_model("textbook").copy()
        _inject_compound_draft_defects(corrupted)

        in_sbml = tmp_path / "draft_input.xml"
        out_sbml = tmp_path / "draft_repaired.xml"
        audit_json = tmp_path / "audit.json"
        write_sbml_model(corrupted, str(in_sbml))
        original_bytes = in_sbml.read_bytes()

        audit = remediate_sbml_file(
            in_sbml,
            output_path=out_sbml,
            report_path=audit_json,
            measure_compression=True,
        )

        assert audit["status"] == "remediated"
        assert audit["egc_detected_initial"] is True
        assert audit["egc_detected_final"] is False
        assert len(audit["bound_diff"]) == 3
        assert out_sbml.exists()
        assert audit_json.exists()
        # Original input SBML must remain completely untouched
        assert in_sbml.read_bytes() == original_bytes

        # Reload repaired SBML from disk and verify all P1/P2 defects are resolved
        reloaded = read_sbml_model(str(out_sbml))
        qc_after = run_model_qc(reloaded)
        actionable_after = [
            i for i in qc_after["issues"] if i["priority"] in {"P1_EGC", "P2_GROWTH_ATPM"}
        ]
        assert actionable_after == []
        assert qc_after["overall_status"] in {"pass", "warning"}
        assert qc_after["metrics"]["egc"]["egc_detected"] is False
        assert reloaded.reactions.get_by_id("ATPM").lower_bound > 0.0

        saved_audit = json.loads(audit_json.read_text(encoding="utf-8"))
        assert saved_audit["status"] == "remediated"

    def test_gzipped_sbml_and_json_model_io_roundtrip(self, tmp_path: Path):
        model = load_model("textbook").copy()
        gz_path = tmp_path / "ecoli.xml.gz"
        json_path = tmp_path / "ecoli.json"

        save_metabolic_model(model, gz_path)
        save_metabolic_model(model, json_path)

        from_gz = load_metabolic_model(gz_path)
        from_json = load_metabolic_model(json_path)

        assert len(from_gz.reactions) == len(model.reactions)
        assert len(from_json.reactions) == len(model.reactions)

    def test_cli_single_file_mode_writes_repaired_output(self, tmp_path: Path):
        corrupted = load_model("textbook").copy()
        corrupted.reactions.get_by_id("ATPM").lower_bound = 0.0
        in_file = tmp_path / "zero_atpm.xml.gz"
        out_file = tmp_path / "fixed_atpm.xml"
        rep_file = tmp_path / "fixed_audit.json"
        save_metabolic_model(corrupted, in_file)

        main(
            [
                "--input",
                str(in_file),
                "--output",
                str(out_file),
                "--report-out",
                str(rep_file),
            ]
        )

        assert out_file.exists()
        assert rep_file.exists()
        audit = json.loads(rep_file.read_text(encoding="utf-8"))
        assert audit["status"] == "remediated"
        assert audit["bound_diff"][0]["reaction_id"] == "ATPM"
