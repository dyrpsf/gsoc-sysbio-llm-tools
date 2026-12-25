"""Tests for sysbio_drylab.harness (closed-loop Alpha Dry Lab)."""

from __future__ import annotations

from typing import Any

import cobra
from cobra.io import load_model

from sysbio_drylab.benchmark import build_default_benchmark_suite, grade_task_submission
from sysbio_drylab.harness import (
    ClosedLoopDryLabHarness,
    WorldModelState,
    measure_context_compression,
    serialize_reactions_compact,
)
from sysbio_drylab.qc_feedback import run_model_qc


class TestClosedLoopDryLabHarness:
    def test_closed_loop_harness_passes_all_qc_benchmark_tasks(self):
        harness = ClosedLoopDryLabHarness()
        report = harness.run_on_benchmark_suite(measure_compression=False)

        assert report["total_qc_tasks"] == 5
        assert report["passed_qc_tasks"] == 5
        assert report["pass_rate"] == 1.0

    def test_world_model_rejects_bad_patches_and_recovers_on_retry(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_03_proton_pump_egc_remediation"]

        scripted_proposals: list[list[dict[str, Any]]] = [
            # Attempt 1: hallucinated reaction ID -> rejected by grounding guard
            [{"reaction_id": "R_HALLUCINATED", "lower_bound": 0.0}],
            # Attempt 2: lazy ATPS4r knockout -> rejected by growth preservation guard
            [{"reaction_id": "ATPS4r", "lower_bound": 0.0, "upper_bound": 0.0}],
            # Attempt 3: targeted THD2 reversibility fix -> accepted
            [{"reaction_id": "THD2", "lower_bound": 0.0}],
        ]
        call_idx = {"n": 0}

        def scripted_proposer(
            model: cobra.Model,
            world_state: WorldModelState,
        ) -> list[dict[str, Any]]:
            idx = call_idx["n"]
            call_idx["n"] += 1
            if idx == 1:
                assert len(world_state.rejected_attempts) == 1
            if idx == 2:
                assert len(world_state.rejected_attempts) == 2
            return scripted_proposals[idx] if idx < len(scripted_proposals) else []

        harness = ClosedLoopDryLabHarness(proposer=scripted_proposer)
        result = harness.run(task.model, max_iterations=5)

        assert result["status"] == "remediated"
        assert result["iterations"] == 3
        assert len(result["rejected_attempts"]) == 2
        assert len(result["accepted_edits"]) == 1
        assert result["accepted_edits"][0]["reaction_id"] == "THD2"
        assert result["egc_detected_final"] is False

        graded = grade_task_submission(
            task,
            {
                "egc_detected": result["egc_detected_initial"],
                "edits": result["accepted_edits"],
            },
        )
        assert graded["passed"] is True

    def test_compact_serialization_and_sbml_context_compression(self):
        model = load_model("textbook")
        compact = serialize_reactions_compact(model, ["PFK", "ATPM"])
        assert "PFK:" in compact
        assert "ATPM:" in compact
        assert "GPR:" in compact

        qc = run_model_qc(model)
        compression = measure_context_compression(model, qc)
        assert compression["raw_sbml_chars"] > compression["compact_context_chars"]
        assert compression["compression_ratio"] > 5.0
        assert compression["token_savings_percent"] > 80.0
