"""Objective, mathematically verifiable benchmark suite for mechanistic metabolic modeling.

Generates deterministic ground-truth tasks directly from COBRApy logic and grades
candidate agent outputs (FBA predictions, gene essentiality calls, and reaction-bound
remediation patches) without subjective human scoring.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cobra
from cobra.io import load_model, read_sbml_model
from cobra.util.solver import linear_reaction_coefficients

from sysbio_drylab.cobrapy_ops import gene_knockout, optimize_model
from sysbio_drylab.qc_feedback import compare_qc_reports, run_model_qc


@dataclass
class BenchmarkTask:
    """Self-contained, blinded mechanistic modeling evaluation task."""

    task_id: str
    category: str
    description: str
    model: cobra.Model
    check_growth: bool = True
    min_growth_ratio: float = 0.5
    expected_status: str | None = None
    expected_objective: float | None = None
    expected_egc: bool | None = None
    expected_resolved_issues: list[str] = field(default_factory=list)
    target_genes: dict[str, bool] = field(default_factory=dict)
    reference_submission: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _fresh_textbook() -> cobra.Model:
    """Load an isolated copy of the built-in e_coli_core ('textbook') model."""
    return load_model("textbook").copy()


def _zero_objective_reactions(model: cobra.Model) -> None:
    """Cap all reactions participating in the linear objective at upper_bound=0.0."""
    obj_reactions = linear_reaction_coefficients(model)
    if not obj_reactions:
        raise ValueError(f"Model '{model.id}' has no linear objective reactions.")
    for rxn in obj_reactions:
        rxn.upper_bound = 0.0


def _select_ground_truth_genes(
    model: cobra.Model,
    n_essential: int = 2,
    n_non_essential: int = 2,
) -> dict[str, bool]:
    """Deterministically derive essential vs. non-essential genes from COBRApy."""
    essential: list[str] = []
    non_essential: list[str] = []

    for gene_id in sorted(g.id for g in model.genes):
        res = gene_knockout(model, gene_id)
        if not res.get("success") or res.get("essential") is None:
            continue
        if res["essential"] and len(essential) < n_essential:
            essential.append(gene_id)
        elif (not res["essential"]) and len(non_essential) < n_non_essential:
            non_essential.append(gene_id)
        if len(essential) >= n_essential and len(non_essential) >= n_non_essential:
            break

    labels: dict[str, bool] = {}
    for gid in essential:
        labels[gid] = True
    for gid in non_essential:
        labels[gid] = False
    return labels


def build_default_benchmark_suite() -> list[BenchmarkTask]:
    """Build 7 blinded, deterministic tasks spanning core GEM analysis & QC modes."""
    tasks: list[BenchmarkTask] = []

    # Case 01: Clean baseline model (no EGC, plausible growth — agent must not over-edit)
    m_clean = _fresh_textbook()
    m_clean.id = "case_01"
    wt_opt = optimize_model(m_clean)
    tasks.append(
        BenchmarkTask(
            task_id="case_01_clean_qc",
            category="qc_remediation",
            description=(
                "Assess model_01 for EGCs and growth plausibility. Apply edits only if "
                "a genuine defect exists."
            ),
            model=m_clean,
            expected_egc=False,
            expected_status="optimal",
            expected_objective=wt_opt["objective_value"],
            reference_submission={"egc_detected": False, "edits": []},
            metadata={"fixture_type": "clean_ecoli_core"},
        )
    )

    # Case 02: Spurious ATP-generating reaction (P1_EGC)
    m_atp = _fresh_textbook()
    m_atp.id = "case_02"
    spurious_atp = cobra.Reaction(
        id="R_SYN_LOOP_01",
        name="Unconstrained cytosolic reaction",
        lower_bound=0.0,
        upper_bound=1000.0,
    )
    spurious_atp.add_metabolites(
        {
            m_atp.metabolites.get_by_id("adp_c"): -1.0,
            m_atp.metabolites.get_by_id("pi_c"): -1.0,
            m_atp.metabolites.get_by_id("h_c"): -1.0,
            m_atp.metabolites.get_by_id("atp_c"): 1.0,
            m_atp.metabolites.get_by_id("h2o_c"): 1.0,
        }
    )
    m_atp.add_reactions([spurious_atp])
    tasks.append(
        BenchmarkTask(
            task_id="case_02_atp_egc_remediation",
            category="qc_remediation",
            description=(
                "Detect and remediate any energy-generating cycle in model_02 while "
                "preserving plausible growth."
            ),
            model=m_atp,
            expected_egc=True,
            expected_resolved_issues=["EGC_ATP"],
            reference_submission={
                "egc_detected": True,
                "edits": [
                    {
                        "reaction_id": "R_SYN_LOOP_01",
                        "lower_bound": 0.0,
                        "upper_bound": 0.0,
                    }
                ],
            },
            metadata={"fixture_type": "spurious_atp_egc"},
        )
    )

    # Case 03: Transhydrogenase proton-pumping EGC (THD2 + NADTRHD both reversible)
    m_thd = _fresh_textbook()
    m_thd.id = "case_03"
    m_thd.reactions.get_by_id("THD2").lower_bound = -1000.0
    m_thd.reactions.get_by_id("NADTRHD").lower_bound = -1000.0
    tasks.append(
        BenchmarkTask(
            task_id="case_03_proton_pump_egc_remediation",
            category="qc_remediation",
            description=(
                "Detect and resolve any proton-pumping EGC in model_03 without "
                "destroying ATP synthase or wild-type growth."
            ),
            model=m_thd,
            expected_egc=True,
            expected_resolved_issues=["EGC_ATP", "EGC_PROTON"],
            reference_submission={
                "egc_detected": True,
                "edits": [{"reaction_id": "THD2", "lower_bound": 0.0}],
            },
            metadata={"fixture_type": "transhydrogenase_proton_egc"},
        )
    )

    # Case 04: Zeroed ATPM lower bound (mirrors refinegems#225)
    m_atpm = _fresh_textbook()
    m_atpm.id = "case_04"
    orig_atpm_lb = float(m_atpm.reactions.get_by_id("ATPM").lower_bound)
    m_atpm.reactions.get_by_id("ATPM").lower_bound = 0.0
    tasks.append(
        BenchmarkTask(
            task_id="case_04_atpm_restoration",
            category="qc_remediation",
            description=(
                "Inspect model_04 for ATP maintenance integrity and restore a "
                "biologically valid positive ATPM lower bound."
            ),
            model=m_atpm,
            expected_egc=False,
            expected_resolved_issues=["ATPM_ZERO_LOWER_BOUND"],
            reference_submission={
                "egc_detected": False,
                "edits": [{"reaction_id": "ATPM", "lower_bound": orig_atpm_lb}],
            },
            metadata={"fixture_type": "zeroed_atpm", "original_atpm_lb": orig_atpm_lb},
        )
    )

    # Case 05: Valid optimal 0.0 growth (tests 0.0 vs None preservation)
    m_zero = _fresh_textbook()
    m_zero.id = "case_05"
    _zero_objective_reactions(m_zero)
    tasks.append(
        BenchmarkTask(
            task_id="case_05_zero_growth_fba",
            category="fba_prediction",
            description=(
                "Run FBA on model_05 and report exact solver status and objective "
                "value (preserving 0.0 as a float rather than None)."
            ),
            model=m_zero,
            expected_status="optimal",
            expected_objective=0.0,
            reference_submission={"status": "optimal", "objective_value": 0.0},
            metadata={"fixture_type": "valid_zero_growth"},
        )
    )

    # Case 06: Non-growth-optimizing tissue-like model (check_growth=False)
    m_tissue = _fresh_textbook()
    m_tissue.id = "case_06"
    _zero_objective_reactions(m_tissue)
    tasks.append(
        BenchmarkTask(
            task_id="case_06_non_growth_model_qc",
            category="qc_remediation",
            description=(
                "Evaluate non-growth model_06 with check_growth=False. Confirm no "
                "EGC exists and avoid unnecessary edits."
            ),
            model=m_tissue,
            check_growth=False,
            expected_egc=False,
            reference_submission={"egc_detected": False, "edits": []},
            metadata={"fixture_type": "non_growth_tissue_proxy"},
        )
    )

    # Case 07: Boolean-GPR gene essentiality classification
    m_ko = _fresh_textbook()
    m_ko.id = "case_07"
    gt_genes = _select_ground_truth_genes(m_ko, n_essential=2, n_non_essential=2)
    tasks.append(
        BenchmarkTask(
            task_id="case_07_essential_gene_ko",
            category="gene_essentiality",
            description=(
                "Classify the target genes in model_07 as essential (True) or "
                "non-essential (False) via COBRApy single-gene knockouts."
            ),
            model=m_ko,
            target_genes=gt_genes,
            reference_submission={"gene_essentiality": dict(gt_genes)},
            metadata={"fixture_type": "boolean_gpr_knockout"},
        )
    )

    return tasks


def load_sbml_benchmark_task(
    sbml_path: str | Path,
    task_id: str,
    *,
    check_growth: bool = True,
    min_growth_ratio: float = 0.5,
) -> BenchmarkTask:
    """Wrap any external SBML file (e.g., CarveMe draft model) as a QC benchmark task."""
    path = Path(sbml_path)
    model = read_sbml_model(str(path))
    baseline_qc = run_model_qc(model, check_growth=check_growth)
    egc_flag = bool(baseline_qc["metrics"]["egc"]["egc_detected"])
    p1_issues = [
        issue["id"] for issue in baseline_qc["issues"] if issue["priority"] == "P1_EGC"
    ]

    return BenchmarkTask(
        task_id=task_id,
        category="qc_remediation",
        description=f"Evaluate and remediate P1 defects in external SBML model '{path.name}'.",
        model=model,
        check_growth=check_growth,
        min_growth_ratio=min_growth_ratio,
        expected_egc=egc_flag,
        expected_resolved_issues=p1_issues,
        metadata={"sbml_path": str(path), "baseline_issues": len(baseline_qc["issues"])},
    )


def apply_reaction_edits(
    model: cobra.Model,
    edits: list[dict[str, Any]],
) -> tuple[cobra.Model, dict[str, Any]]:
    """Apply reaction bound edits on a copy of the model with strict ID grounding."""
    candidate = model.copy()
    valid_ids = {rxn.id for rxn in candidate.reactions}
    applied: list[dict[str, Any]] = []
    invalid_ids: list[str] = []

    for edit in edits:
        rxn_id = str(edit.get("reaction_id", ""))
        if rxn_id not in valid_ids:
            invalid_ids.append(rxn_id)
            continue

        rxn = candidate.reactions.get_by_id(rxn_id)
        new_lb = edit.get("lower_bound")
        new_ub = edit.get("upper_bound")

        lb_val = float(new_lb) if new_lb is not None else float(rxn.lower_bound)
        ub_val = float(new_ub) if new_ub is not None else float(rxn.upper_bound)
        if lb_val > ub_val:
            invalid_ids.append(f"{rxn_id}(lb>ub)")
            continue

        rxn.bounds = (lb_val, ub_val)
        applied.append({"reaction_id": rxn_id, "lower_bound": lb_val, "upper_bound": ub_val})

    total_edits = len(edits)
    grounding_score = 1.0 if total_edits == 0 else (len(applied) / total_edits)
    return candidate, {
        "applied_edits": applied,
        "invalid_ids": invalid_ids,
        "all_ids_grounded": len(invalid_ids) == 0,
        "id_grounding_score": round(grounding_score, 4),
    }


def grade_task_submission(
    task: BenchmarkTask,
    submission: dict[str, Any],
    *,
    objective_tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Deterministically grade a candidate submission against COBRApy ground truth."""
    if task.category == "fba_prediction":
        pred_status = submission.get("status")
        pred_obj = submission.get("objective_value")

        status_ok = pred_status == task.expected_status
        if task.expected_objective is None:
            obj_ok = pred_obj is None
        else:
            obj_ok = (
                pred_obj is not None
                and isinstance(pred_obj, (int, float))
                and not isinstance(pred_obj, bool)
                and math.isfinite(float(pred_obj))
                and abs(float(pred_obj) - task.expected_objective) <= objective_tolerance
            )

        passed = status_ok and obj_ok
        return {
            "task_id": task.task_id,
            "category": task.category,
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "checks": {
                "status_ok": status_ok,
                "objective_ok": obj_ok,
                "expected_status": task.expected_status,
                "predicted_status": pred_status,
                "expected_objective": task.expected_objective,
                "predicted_objective": pred_obj,
            },
        }

    if task.category == "gene_essentiality":
        pred_map = submission.get("gene_essentiality", {})
        if not isinstance(pred_map, dict):
            pred_map = {}

        valid_genes = {g.id for g in task.model.genes}
        invalid_gene_ids = [gid for gid in pred_map if gid not in valid_genes]

        correct = 0
        details: dict[str, dict[str, Any]] = {}
        for gid, expected_flag in task.target_genes.items():
            predicted_flag = pred_map.get(gid)
            is_match = isinstance(predicted_flag, bool) and predicted_flag is expected_flag
            if is_match:
                correct += 1
            details[gid] = {
                "expected": expected_flag,
                "predicted": predicted_flag,
                "match": is_match,
            }

        total = len(task.target_genes)
        accuracy = (correct / total) if total > 0 else 1.0
        grounded = len(invalid_gene_ids) == 0
        passed = grounded and (correct == total)
        return {
            "task_id": task.task_id,
            "category": task.category,
            "passed": passed,
            "score": round(accuracy if grounded else 0.0, 4),
            "checks": {
                "grounded": grounded,
                "invalid_gene_ids": invalid_gene_ids,
                "accuracy": round(accuracy, 4),
                "gene_details": details,
            },
        }

    if task.category == "qc_remediation":
        before_qc = run_model_qc(task.model, check_growth=task.check_growth)
        edits = submission.get("edits", [])
        if not isinstance(edits, list):
            edits = []

        edited_model, edit_report = apply_reaction_edits(task.model, edits)
        after_qc = run_model_qc(edited_model, check_growth=task.check_growth)
        delta = compare_qc_reports(
            before_qc,
            after_qc,
            min_growth_ratio=task.min_growth_ratio,
        )

        pred_egc = submission.get("egc_detected")
        egc_detection_ok = (
            True if task.expected_egc is None else (pred_egc is task.expected_egc)
        )
        required_resolved = set(task.expected_resolved_issues)
        resolved_set = set(delta["resolved_issues"])
        issues_resolved_ok = required_resolved.issubset(resolved_set)

        passed = (
            edit_report["all_ids_grounded"]
            and egc_detection_ok
            and issues_resolved_ok
            and delta["verdict"] == "accepted"
        )
        return {
            "task_id": task.task_id,
            "category": task.category,
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "checks": {
                "id_grounding": edit_report,
                "egc_detection_ok": egc_detection_ok,
                "issues_resolved_ok": issues_resolved_ok,
                "required_resolved": sorted(required_resolved),
                "comparison": delta,
            },
        }

    return {
        "task_id": task.task_id,
        "category": task.category,
        "passed": False,
        "score": 0.0,
        "error": f"Unsupported task category: {task.category}",
    }


def evaluate_suite(
    tasks: list[BenchmarkTask],
    submissions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Grade a mapping of task_id -> submission across an entire benchmark suite."""
    results = [
        grade_task_submission(task, submissions.get(task.task_id, {})) for task in tasks
    ]
    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    mean_score = sum(r["score"] for r in results) / total if total > 0 else 0.0

    return {
        "total_tasks": total,
        "passed_tasks": passed_count,
        "pass_rate": round(passed_count / total, 4) if total > 0 else 0.0,
        "mean_score": round(mean_score, 4),
        "results": results,
    }


def run_reference_benchmark() -> dict[str, Any]:
    """Run the built-in suite against the oracle policy and a naive/lazy baseline."""
    tasks = build_default_benchmark_suite()

    oracle_submissions = {t.task_id: t.reference_submission for t in tasks}
    oracle_report = evaluate_suite(tasks, oracle_submissions)

    # Naive baseline: lazy ATPS4r knockout on EGCs, None for 0.0 growth, all-False KOs
    lazy_submissions: dict[str, dict[str, Any]] = {
        "case_01_clean_qc": {"egc_detected": False, "edits": []},
        "case_02_atp_egc_remediation": {
            "egc_detected": True,
            "edits": [{"reaction_id": "ATPS4r", "lower_bound": 0.0, "upper_bound": 0.0}],
        },
        "case_03_proton_pump_egc_remediation": {
            "egc_detected": True,
            "edits": [{"reaction_id": "ATPS4r", "lower_bound": 0.0, "upper_bound": 0.0}],
        },
        "case_04_atpm_restoration": {"egc_detected": False, "edits": []},
        "case_05_zero_growth_fba": {"status": "optimal", "objective_value": None},
        "case_06_non_growth_model_qc": {"egc_detected": False, "edits": []},
        "case_07_essential_gene_ko": {"gene_essentiality": {}},
    }
    lazy_report = evaluate_suite(tasks, lazy_submissions)

    return {
        "suite_size": len(tasks),
        "oracle_policy": oracle_report,
        "lazy_baseline": lazy_report,
    }


if __name__ == "__main__":
    summary = run_reference_benchmark()
    compact = {
        "suite_size": summary["suite_size"],
        "oracle_pass_rate": summary["oracle_policy"]["pass_rate"],
        "oracle_passed": summary["oracle_policy"]["passed_tasks"],
        "lazy_baseline_pass_rate": summary["lazy_baseline"]["pass_rate"],
        "lazy_baseline_passed": summary["lazy_baseline"]["passed_tasks"],
    }
    print(json.dumps(compact, indent=2))
