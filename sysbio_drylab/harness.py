"""Closed-loop Alpha Dry Lab harness (Detect -> Propose -> Patch -> Reassess).

Combines a Structured World Model, compact reaction serialization (avoiding raw
SBML XML context bloat), a swappable proposer interface (offline heuristic or
LLM callback), and deterministic Critic verification via compare_qc_reports.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cobra
from cobra.io import write_sbml_model
from cobra.util.solver import linear_reaction_coefficients

from sysbio_drylab.benchmark import (
    BenchmarkTask,
    apply_reaction_edits,
    build_default_benchmark_suite,
    grade_task_submission,
)
from sysbio_drylab.qc_feedback import compare_qc_reports, run_model_qc

ACTIONABLE_PRIORITIES = {"P1_EGC", "P2_GROWTH_ATPM"}

EditProposer = Callable[[cobra.Model, "WorldModelState"], list[dict[str, Any]]]


def serialize_reactions_compact(
    model: cobra.Model,
    reaction_ids: list[str],
    max_reactions: int = 15,
) -> str:
    """Serialize selected reactions into concise, Antimony-style text for LLMs."""
    lines = [
        f"# Model: {model.id} "
        f"(reactions={len(model.reactions)}, metabolites={len(model.metabolites)}, "
        f"genes={len(model.genes)})"
    ]
    seen: set[str] = set()
    included = 0

    for rid in reaction_ids:
        if rid in seen or rid not in model.reactions:
            continue
        seen.add(rid)
        if included >= max_reactions:
            remaining = len(set(reaction_ids) - seen) + 1
            lines.append(f"# ... {remaining} additional reaction(s) omitted")
            break

        rxn = model.reactions.get_by_id(rid)
        gpr = rxn.gene_reaction_rule or "none"
        lines.append(
            f"{rxn.id}: {rxn.reaction} "
            f"[{rxn.lower_bound:g}, {rxn.upper_bound:g}] | GPR: {gpr}"
        )
        included += 1

    return "\n".join(lines)


def _collect_focus_reaction_ids(model: cobra.Model, qc_report: dict[str, Any]) -> list[str]:
    """Collect reaction IDs implicated by P1/P2 QC issues for focused serialization."""
    focus: list[str] = []
    for issue in qc_report.get("issues", []):
        if issue.get("priority") in ACTIONABLE_PRIORITIES:
            for rid in issue.get("affected_ids", []):
                if rid in model.reactions and rid not in focus:
                    focus.append(rid)
    return focus


def _egc_cycle_reaction_ids(qc_report: dict[str, Any]) -> set[str]:
    """Return all reaction IDs currently participating in active P1_EGC cycles."""
    rxns: set[str] = set()
    for issue in qc_report.get("issues", []):
        if issue.get("priority") == "P1_EGC":
            rxns.update(issue.get("affected_ids", []))
    return rxns


def measure_context_compression(
    model: cobra.Model,
    qc_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare raw SBML XML size against the compact QC + reaction text payload."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        sbml_path = Path(tmp_dir) / "model.xml"
        write_sbml_model(model, str(sbml_path))
        raw_sbml_chars = len(sbml_path.read_text(encoding="utf-8"))

    focus_ids = _collect_focus_reaction_ids(model, qc_report)
    compact_rxns = serialize_reactions_compact(model, focus_ids)
    compact_qc = {
        "model_id": qc_report.get("model_id"),
        "overall_status": qc_report.get("overall_status"),
        "issues": qc_report.get("issues", []),
    }
    compact_payload = json.dumps(compact_qc, separators=(",", ":")) + "\n" + compact_rxns
    compact_chars = len(compact_payload)

    ratio = (raw_sbml_chars / compact_chars) if compact_chars > 0 else 1.0
    savings_pct = (
        100.0 * (1.0 - (compact_chars / raw_sbml_chars)) if raw_sbml_chars > 0 else 0.0
    )

    return {
        "raw_sbml_chars": raw_sbml_chars,
        "compact_context_chars": compact_chars,
        "compression_ratio": round(ratio, 2),
        "estimated_raw_tokens": raw_sbml_chars // 4,
        "estimated_compact_tokens": compact_chars // 4,
        "token_savings_percent": round(savings_pct, 2),
    }


def _edit_signature(edits: list[dict[str, Any]]) -> str:
    """Create a canonical key for deduplicating candidate edit proposals."""
    normalized = sorted(
        (
            str(e.get("reaction_id", "")),
            None if e.get("lower_bound") is None else float(e["lower_bound"]),
            None if e.get("upper_bound") is None else float(e["upper_bound"]),
        )
        for e in edits
    )
    return json.dumps(normalized)


@dataclass
class WorldModelState:
    """Structured World Model tracking state across closed-loop iterations."""

    model_id: str
    check_growth: bool
    baseline_qc: dict[str, Any]
    current_qc: dict[str, Any]
    compact_context: str = ""
    accepted_edits: list[dict[str, Any]] = field(default_factory=list)
    rejected_attempts: list[dict[str, Any]] = field(default_factory=list)
    tried_signatures: set[str] = field(default_factory=set)
    iteration_logs: list[dict[str, Any]] = field(default_factory=list)

    def has_actionable_issues(self) -> bool:
        """Return True if any P1_EGC or P2_GROWTH_ATPM issue remains."""
        return any(
            issue.get("priority") in ACTIONABLE_PRIORITIES
            for issue in self.current_qc.get("issues", [])
        )


class HeuristicRepairProposer:
    """Offline deterministic proposer prioritizing P1_EGC then P2_GROWTH_ATPM."""

    def __init__(self, default_atpm_lb: float = 1.0) -> None:
        self.default_atpm_lb = default_atpm_lb

    def __call__(
        self,
        model: cobra.Model,
        world_state: WorldModelState,
    ) -> list[dict[str, Any]]:
        """Propose the next untried single-step remediation edit."""
        objective_ids = {rxn.id for rxn in linear_reaction_coefficients(model)}
        issues = world_state.current_qc.get("issues", [])

        # Priority 1: Energy-Generating Cycles
        egc_issues = [i for i in issues if i.get("priority") == "P1_EGC"]
        if egc_issues:
            candidate_rxns: list[str] = []
            for issue in egc_issues:
                for rid in issue.get("affected_ids", []):
                    if (
                        rid in model.reactions
                        and rid not in objective_ids
                        and rid not in candidate_rxns
                    ):
                        candidate_rxns.append(rid)

            for rid in candidate_rxns:
                rxn = model.reactions.get_by_id(rid)
                candidate_edits: list[list[dict[str, Any]]] = []
                if rxn.lower_bound < 0.0 and rxn.upper_bound > 0.0:
                    candidate_edits.append([{"reaction_id": rid, "lower_bound": 0.0}])
                    candidate_edits.append([{"reaction_id": rid, "upper_bound": 0.0}])
                elif rxn.lower_bound < 0.0 or rxn.upper_bound > 0.0:
                    candidate_edits.append(
                        [{"reaction_id": rid, "lower_bound": 0.0, "upper_bound": 0.0}]
                    )

                for proposal in candidate_edits:
                    if _edit_signature(proposal) not in world_state.tried_signatures:
                        return proposal

        # Priority 2: Zeroed ATPM lower bound
        for issue in issues:
            if issue.get("id") == "ATPM_ZERO_LOWER_BOUND":
                edits = [
                    {"reaction_id": rid, "lower_bound": self.default_atpm_lb}
                    for rid in issue.get("affected_ids", [])
                    if rid in model.reactions
                ]
                if edits and _edit_signature(edits) not in world_state.tried_signatures:
                    return edits

        return []


class ClosedLoopDryLabHarness:
    """Autonomous Detect -> Propose -> Patch -> Reassess Dry Lab loop."""

    def __init__(self, proposer: EditProposer | None = None) -> None:
        self.proposer: EditProposer = (
            proposer if proposer is not None else HeuristicRepairProposer()
        )

    def run(
        self,
        model: cobra.Model,
        *,
        check_growth: bool = True,
        min_growth_ratio: float = 0.5,
        max_iterations: int = 8,
        measure_compression: bool = False,
    ) -> dict[str, Any]:
        """Execute the closed-loop QC remediation workflow on a copy of the model."""
        t0 = time.perf_counter()
        working_model = model.copy()
        baseline_qc = run_model_qc(working_model, check_growth=check_growth)

        focus_ids = _collect_focus_reaction_ids(working_model, baseline_qc)
        world = WorldModelState(
            model_id=working_model.id,
            check_growth=check_growth,
            baseline_qc=baseline_qc,
            current_qc=baseline_qc,
            compact_context=serialize_reactions_compact(working_model, focus_ids),
        )

        compression_stats = (
            measure_context_compression(working_model, baseline_qc)
            if measure_compression
            else None
        )

        if not world.has_actionable_issues():
            elapsed = round(time.perf_counter() - t0, 4)
            return {
                "model_id": working_model.id,
                "status": "clean",
                "iterations": 0,
                "egc_detected_initial": bool(baseline_qc["metrics"]["egc"]["egc_detected"]),
                "egc_detected_final": bool(baseline_qc["metrics"]["egc"]["egc_detected"]),
                "accepted_edits": [],
                "rejected_attempts": [],
                "iteration_logs": [],
                "baseline_qc": baseline_qc,
                "final_qc": baseline_qc,
                "compression": compression_stats,
                "elapsed_seconds": elapsed,
                "remediated_model": working_model,
            }

        for step in range(1, max_iterations + 1):
            if not world.has_actionable_issues():
                break

            proposal = self.proposer(working_model, world)
            if not proposal:
                break

            sig = _edit_signature(proposal)
            world.tried_signatures.add(sig)

            candidate_model, grounding = apply_reaction_edits(working_model, proposal)
            if not grounding["all_ids_grounded"]:
                rejection = {
                    "iteration": step,
                    "edits": proposal,
                    "reason": f"ungrounded_ids:{grounding['invalid_ids']}",
                }
                world.rejected_attempts.append(rejection)
                world.iteration_logs.append({"iteration": step, "outcome": "rejected"})
                continue

            candidate_qc = run_model_qc(candidate_model, check_growth=check_growth)
            delta = compare_qc_reports(
                world.current_qc,
                candidate_qc,
                min_growth_ratio=min_growth_ratio,
            )

            before_egcs = world.current_qc["metrics"]["egc"]["detected_count"]
            after_egcs = candidate_qc["metrics"]["egc"]["detected_count"]
            before_egc_rxns = _egc_cycle_reaction_ids(world.current_qc)
            after_egc_rxns = _egc_cycle_reaction_ids(candidate_qc)
            edited_ids = {e["reaction_id"] for e in grounding["applied_edits"]}

            strict_egc_progress = (
                after_egcs < before_egcs
                and delta["growth_preserved"] is not False
                and len(delta["new_regressions"]) == 0
            )
            cycle_eliminated_progress = (
                before_egcs > 0
                and after_egcs <= before_egcs
                and bool(edited_ids & before_egc_rxns)
                and not bool(edited_ids & after_egc_rxns)
                and delta["growth_preserved"] is not False
                and len(delta["new_regressions"]) == 0
            )
            accepted = (
                (delta["verdict"] == "accepted")
                or strict_egc_progress
                or cycle_eliminated_progress
            )

            if accepted:
                working_model = candidate_model
                world.current_qc = candidate_qc
                world.accepted_edits.extend(grounding["applied_edits"])
                world.tried_signatures.clear()
                new_focus = _collect_focus_reaction_ids(working_model, candidate_qc)
                world.compact_context = serialize_reactions_compact(working_model, new_focus)
                world.iteration_logs.append(
                    {
                        "iteration": step,
                        "outcome": "accepted",
                        "edits": grounding["applied_edits"],
                        "resolved_issues": delta["resolved_issues"],
                    }
                )
            else:
                world.rejected_attempts.append(
                    {
                        "iteration": step,
                        "edits": proposal,
                        "reason": (
                            f"verdict={delta['verdict']}, "
                            f"egc_after={delta['egc_after']}, "
                            f"growth_preserved={delta['growth_preserved']}, "
                            f"regressions={delta['new_regressions']}"
                        ),
                    }
                )
                world.iteration_logs.append(
                    {
                        "iteration": step,
                        "outcome": "rejected",
                        "edits": proposal,
                    }
                )

        final_status = "remediated" if not world.has_actionable_issues() else "unresolved"
        elapsed = round(time.perf_counter() - t0, 4)

        return {
            "model_id": working_model.id,
            "status": final_status,
            "iterations": len(world.iteration_logs),
            "egc_detected_initial": bool(baseline_qc["metrics"]["egc"]["egc_detected"]),
            "egc_detected_final": bool(world.current_qc["metrics"]["egc"]["egc_detected"]),
            "accepted_edits": world.accepted_edits,
            "rejected_attempts": world.rejected_attempts,
            "iteration_logs": world.iteration_logs,
            "baseline_qc": baseline_qc,
            "final_qc": world.current_qc,
            "compression": compression_stats,
            "elapsed_seconds": elapsed,
            "remediated_model": working_model,
        }

    def run_on_benchmark_suite(
        self,
        tasks: list[BenchmarkTask] | None = None,
        *,
        max_iterations: int = 8,
        measure_compression: bool = True,
    ) -> dict[str, Any]:
        """Run the closed-loop harness across all QC remediation benchmark tasks."""
        all_tasks = tasks if tasks is not None else build_default_benchmark_suite()
        qc_tasks = [t for t in all_tasks if t.category == "qc_remediation"]

        task_summaries: list[dict[str, Any]] = []
        passed = 0

        for task in qc_tasks:
            run_res = self.run(
                task.model,
                check_growth=task.check_growth,
                min_growth_ratio=task.min_growth_ratio,
                max_iterations=max_iterations,
                measure_compression=measure_compression,
            )
            submission = {
                "egc_detected": run_res["egc_detected_initial"],
                "edits": run_res["accepted_edits"],
            }
            graded = grade_task_submission(task, submission)
            if graded["passed"]:
                passed += 1

            task_summaries.append(
                {
                    "task_id": task.task_id,
                    "status": run_res["status"],
                    "passed": graded["passed"],
                    "iterations": run_res["iterations"],
                    "accepted_edits_count": len(run_res["accepted_edits"]),
                    "rejected_attempts_count": len(run_res["rejected_attempts"]),
                    "compression": run_res["compression"],
                    "elapsed_seconds": run_res["elapsed_seconds"],
                }
            )

        total = len(qc_tasks)
        return {
            "total_qc_tasks": total,
            "passed_qc_tasks": passed,
            "pass_rate": round(passed / total, 4) if total > 0 else 0.0,
            "tasks": task_summaries,
        }


if __name__ == "__main__":
    harness = ClosedLoopDryLabHarness()
    report = harness.run_on_benchmark_suite(measure_compression=True)
    print(json.dumps(report, indent=2))
