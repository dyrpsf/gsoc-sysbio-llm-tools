"""Tests for the genome-scale (iJO1366, 2,583 reactions) benchmark & stress suite."""

from __future__ import annotations

import json
from pathlib import Path

from sysbio_drylab.benchmark import grade_task_submission
from sysbio_drylab.genome_scale import (
    build_genome_scale_benchmark_suite,
    export_evaluation_artifacts,
    run_genome_scale_reference_benchmark,
)
from sysbio_drylab.harness import ClosedLoopDryLabHarness, measure_context_compression
from sysbio_drylab.qc_feedback import run_model_qc


class TestGenomeScaleStressSuite:
    def test_ijo1366_oracle_passes_all_and_lazy_baseline_is_caught(self):
        summary = run_genome_scale_reference_benchmark()
        assert summary["suite_size"] == 5
        assert summary["oracle_policy"]["passed_tasks"] == 5
        assert summary["oracle_policy"]["pass_rate"] == 1.0
        # Lazy ATPS4rpp knockout fails EGC cases and empty KOs fail essentiality
        assert summary["lazy_baseline"]["passed_tasks"] == 1
        assert summary["lazy_baseline"]["pass_rate"] == 0.2

    def test_lazy_atps4rpp_knockout_is_rejected_on_periplasmic_egc(self):
        tasks = {t.task_id: t for t in build_genome_scale_benchmark_suite()}
        task = tasks["gem_03_ijo1366_periplasmic_egc"]
        atps_id = "ATPS4rpp" if "ATPS4rpp" in task.model.reactions else "ATPS4r"

        res = grade_task_submission(
            task,
            {
                "egc_detected": True,
                "edits": [{"reaction_id": atps_id, "lower_bound": 0.0, "upper_bound": 0.0}],
            },
        )
        assert res["passed"] is False
        assert res["checks"]["comparison"]["verdict"] == "rejected"
        assert res["checks"]["comparison"]["growth_preserved"] is False

    def test_closed_loop_harness_remediates_all_ijo1366_qc_tasks(self):
        tasks = build_genome_scale_benchmark_suite()
        harness = ClosedLoopDryLabHarness()
        report = harness.run_on_benchmark_suite(
            tasks=tasks,
            max_iterations=10,
            measure_compression=False,
        )

        assert report["total_qc_tasks"] == 4
        assert report["passed_qc_tasks"] == 4
        assert report["pass_rate"] == 1.0

    def test_ijo1366_multi_megabyte_sbml_context_compression(self):
        tasks = {t.task_id: t for t in build_genome_scale_benchmark_suite()}
        task = tasks["gem_02_ijo1366_atp_egc"]
        qc = run_model_qc(task.model)

        stats = measure_context_compression(task.model, qc)
        # Raw iJO1366 SBML XML is multi-megabyte (~1M+ estimated tokens)
        assert stats["raw_sbml_chars"] > 1_000_000
        assert stats["compression_ratio"] > 500.0
        assert stats["token_savings_percent"] > 99.8

    def test_export_evaluation_artifacts_writes_json_and_markdown(self, tmp_path: Path):
        fake_report = {
            "total_qc_tasks": 1,
            "passed_qc_tasks": 1,
            "pass_rate": 1.0,
            "tasks": [
                {
                    "task_id": "gem_02_ijo1366_atp_egc",
                    "status": "remediated",
                    "passed": True,
                    "iterations": 1,
                    "accepted_edits_count": 1,
                    "rejected_attempts_count": 0,
                    "elapsed_seconds": 1.25,
                }
            ],
        }
        paths = export_evaluation_artifacts(
            tmp_path,
            "ijo1366_test",
            fake_report,
            telemetry={
                "model": "gemini-3.5-flash-lite",
                "total_calls": 1,
                "total_tokens": 900,
                "prompt_tokens": 800,
                "completion_tokens": 100,
                "api_errors": 0,
                "parse_failures": 0,
                "last_error": None,
            },
        )

        json_path = Path(paths["json_path"])
        md_path = Path(paths["markdown_path"])
        assert json_path.exists()
        assert md_path.exists()

        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["report"]["pass_rate"] == 1.0
        assert loaded["telemetry"]["model"] == "gemini-3.5-flash-lite"
        assert "`gem_02_ijo1366_atp_egc`" in md_path.read_text(encoding="utf-8")
