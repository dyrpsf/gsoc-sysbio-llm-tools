"""Structured Quality Control (QC) feedback for mechanistic metabolic models.

Prioritizes checks in biological severity order:
  1. Energy-Generating Cycles (EGCs) under closed-uptake conditions
  2. Growth plausibility and ATP maintenance (ATPM) integrity
  3. Annotation coverage across metabolites, reactions, and genes
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cobra
from cobra.flux_analysis import pfba

from sysbio_drylab.cobrapy_ops import safe_objective_value

# Standard energy-dissipation reactions (Fritzemeier et al. 2017 subset)
DEFAULT_EGC_DISSIPATION_REACTIONS: dict[str, dict[str, float]] = {
    "ATP": {"atp_c": -1.0, "h2o_c": -1.0, "adp_c": 1.0, "h_c": 1.0, "pi_c": 1.0},
    "NADH": {"nadh_c": -1.0, "nad_c": 1.0, "h_c": 1.0},
    "NADPH": {"nadph_c": -1.0, "nadp_c": 1.0, "h_c": 1.0},
    "PROTON": {"h_e": -1.0, "h_c": 1.0},
}

PRIORITY_RANK = {
    "P1_EGC": 1,
    "P2_GROWTH_ATPM": 2,
    "P3_ANNOTATION": 3,
    "P4_GENERAL": 4,
}


def _truncate_ids(items: list[str], max_items: int) -> tuple[list[str], int]:
    """Return a context-safe slice of IDs along with the original count."""
    total = len(items)
    if total <= max_items:
        return list(items), total
    return list(items[:max_items]), total


def _is_maintenance_reaction(rxn: cobra.Reaction) -> bool:
    """Identify non-growth-associated ATP maintenance reactions."""
    rxn_id = rxn.id.upper()
    rxn_name = (rxn.name or "").lower()
    return rxn_id in {"ATPM", "NGAM"} or "atp maintenance" in rxn_name


def _close_all_uptakes(model: cobra.Model) -> list[str]:
    """Close all boundary nutrient uptakes regardless of orientation."""
    closed: list[str] = []
    for rxn in model.boundary:
        if len(rxn.metabolites) != 1:
            continue
        coeff = next(iter(rxn.metabolites.values()))
        if coeff < 0 and rxn.lower_bound < 0.0:
            rxn.lower_bound = 0.0
            closed.append(rxn.id)
        elif coeff > 0 and rxn.upper_bound > 0.0:
            rxn.upper_bound = 0.0
            closed.append(rxn.id)
    return closed


def detect_egcs(
    model: cobra.Model,
    dissipation_registry: dict[str, dict[str, float]] | None = None,
    flux_tolerance: float = 1e-6,
    max_cycle_reactions: int = 10,
) -> dict[str, Any]:
    """Detect spurious energy-generating cycles without mutating the model.

    Closes all boundary uptakes and temporarily relaxes positive lower bounds on
    maintenance reactions (e.g. ATPM) inside a rollback context.
    """
    registry = dissipation_registry or DEFAULT_EGC_DISSIPATION_REACTIONS
    metabolite_ids = {m.id for m in model.metabolites}

    tested: dict[str, dict[str, Any]] = {}
    skipped: dict[str, list[str]] = {}
    detected_cycles: list[dict[str, Any]] = []
    relaxed_maintenance: dict[str, float] = {}

    with model:
        closed_uptakes = _close_all_uptakes(model)

        for rxn in model.reactions:
            if _is_maintenance_reaction(rxn) and rxn.lower_bound > 0.0:
                relaxed_maintenance[rxn.id] = float(rxn.lower_bound)
                rxn.lower_bound = 0.0

        for carrier_name, stoich in registry.items():
            missing_mets = [m_id for m_id in stoich if m_id not in metabolite_ids]
            if missing_mets:
                skipped[carrier_name] = missing_mets
                continue

            with model:
                test_rxn_id = f"__EGC_DISSIPATION_{carrier_name}__"
                test_rxn = cobra.Reaction(
                    id=test_rxn_id,
                    name=f"EGC test dissipation ({carrier_name})",
                    lower_bound=0.0,
                    upper_bound=1000.0,
                )
                test_rxn.add_metabolites(
                    {
                        model.metabolites.get_by_id(m_id): coeff
                        for m_id, coeff in stoich.items()
                    }
                )
                model.add_reactions([test_rxn])
                model.objective = test_rxn_id

                fba_sol = model.optimize()
                flux_val = safe_objective_value(fba_sol)
                has_egc = flux_val is not None and flux_val > flux_tolerance

                active_reactions: list[str] = []
                if has_egc:
                    try:
                        sol_for_cycle = pfba(model)
                    except Exception:
                        sol_for_cycle = fba_sol

                    if sol_for_cycle.fluxes is not None:
                        ranked = sorted(
                            (
                                (rid, abs(float(val)))
                                for rid, val in sol_for_cycle.fluxes.items()
                                if rid != test_rxn_id
                                and math.isfinite(float(val))
                                and abs(float(val)) > flux_tolerance
                            ),
                            key=lambda pair: pair[1],
                            reverse=True,
                        )
                        active_reactions = [rid for rid, _ in ranked]

                sample_rxns, total_rxns = _truncate_ids(active_reactions, max_cycle_reactions)
                entry = {
                    "carrier": carrier_name,
                    "status": fba_sol.status,
                    "dissipation_flux": flux_val,
                    "egc_detected": has_egc,
                    "cycle_reactions_sample": sample_rxns,
                    "total_cycle_reactions": total_rxns,
                }
                tested[carrier_name] = entry
                if has_egc:
                    detected_cycles.append(entry)

    return {
        "egc_detected": len(detected_cycles) > 0,
        "detected_count": len(detected_cycles),
        "closed_uptakes_count": len(closed_uptakes),
        "relaxed_maintenance_bounds": relaxed_maintenance,
        "tested_carriers": tested,
        "skipped_carriers": skipped,
        "detected_cycles": detected_cycles,
    }


def check_growth_and_atpm(
    model: cobra.Model,
    check_growth: bool = True,
    min_plausible_growth: float = 1e-4,
    max_plausible_growth: float = 5.0,
) -> dict[str, Any]:
    """Evaluate baseline growth plausibility and ATP maintenance (ATPM) constraints."""
    solution = model.optimize()
    growth_val = safe_objective_value(solution)

    maintenance_reactions: list[dict[str, Any]] = []
    for rxn in model.reactions:
        if _is_maintenance_reaction(rxn):
            maintenance_reactions.append(
                {
                    "id": rxn.id,
                    "lower_bound": float(rxn.lower_bound),
                    "upper_bound": float(rxn.upper_bound),
                    "has_positive_lower_bound": float(rxn.lower_bound) > 0.0,
                }
            )

    growth_assessment = "skipped_non_growth_model"
    if check_growth:
        if growth_val is None:
            growth_assessment = "non_optimal"
        elif growth_val <= min_plausible_growth:
            growth_assessment = "no_or_negligible_growth"
        elif growth_val > max_plausible_growth:
            growth_assessment = "excessively_high_growth"
        else:
            growth_assessment = "plausible"

    return {
        "growth_checked": check_growth,
        "status": solution.status,
        "objective_value": growth_val,
        "growth_assessment": growth_assessment,
        "maintenance_reactions": maintenance_reactions,
    }


def check_annotations(model: cobra.Model, max_items: int = 5) -> dict[str, Any]:
    """Summarize annotation completeness for metabolites, reactions, and genes."""

    def _summarize_collection(collection: Any) -> dict[str, Any]:
        total = len(collection)
        missing = [item.id for item in collection if not getattr(item, "annotation", None)]
        annotated = total - len(missing)
        coverage = (annotated / total) if total > 0 else 1.0
        sample, missing_count = _truncate_ids(missing, max_items)
        return {
            "total": total,
            "annotated": annotated,
            "missing_count": missing_count,
            "coverage": round(coverage, 4),
            "missing_sample": sample,
        }

    return {
        "metabolites": _summarize_collection(model.metabolites),
        "reactions": _summarize_collection(model.reactions),
        "genes": _summarize_collection(model.genes),
    }


def run_model_qc(
    model: cobra.Model,
    *,
    check_growth: bool = True,
    min_plausible_growth: float = 1e-4,
    max_plausible_growth: float = 5.0,
    min_annotation_coverage: float = 0.8,
    max_items: int = 5,
    dissipation_registry: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Run prioritized QC checks and emit structured, LLM-ready feedback."""
    egc_result = detect_egcs(
        model,
        dissipation_registry=dissipation_registry,
        max_cycle_reactions=max_items,
    )
    growth_result = check_growth_and_atpm(
        model,
        check_growth=check_growth,
        min_plausible_growth=min_plausible_growth,
        max_plausible_growth=max_plausible_growth,
    )
    annotation_result = check_annotations(model, max_items=max_items)

    issues: list[dict[str, Any]] = []

    # Priority 1: Energy-generating cycles
    for cycle in egc_result["detected_cycles"]:
        carrier = cycle["carrier"]
        issues.append(
            {
                "id": f"EGC_{carrier}",
                "priority": "P1_EGC",
                "severity": "critical",
                "title": f"Spurious {carrier} energy-generating cycle detected",
                "details": (
                    f"Closed-uptake {carrier} dissipation carried flux "
                    f"{cycle['dissipation_flux']:.6g} across "
                    f"{cycle['total_cycle_reactions']} active reaction(s)."
                ),
                "affected_ids": cycle["cycle_reactions_sample"],
                "total_affected": cycle["total_cycle_reactions"],
                "suggested_actions": [
                    "Inspect reversibility and directionality of the active cycle reactions.",
                    "Restrict spurious reversible transport or ATP/proton-pumping steps.",
                    "Re-run QC after edits to verify EGC resolution and growth preservation.",
                ],
            }
        )

    # Priority 2: Growth behavior and ATP maintenance
    if check_growth:
        assessment = growth_result["growth_assessment"]
        if assessment == "non_optimal":
            issues.append(
                {
                    "id": "GROWTH_NON_OPTIMAL",
                    "priority": "P2_GROWTH_ATPM",
                    "severity": "high",
                    "title": "Baseline optimization did not reach an optimal solution",
                    "details": f"Solver returned status '{growth_result['status']}'.",
                    "affected_ids": [],
                    "total_affected": 0,
                    "suggested_actions": [
                        "Inspect exchange bounds and forced lower bounds (e.g., ATPM).",
                        "Verify biomass precursors can be synthesized under this medium.",
                    ],
                }
            )
        elif assessment == "no_or_negligible_growth":
            issues.append(
                {
                    "id": "GROWTH_ZERO",
                    "priority": "P2_GROWTH_ATPM",
                    "severity": "high",
                    "title": "Model predicts zero or negligible growth",
                    "details": (
                        f"Optimal objective value is {growth_result['objective_value']:.6g} "
                        f"(below threshold {min_plausible_growth})."
                    ),
                    "affected_ids": [],
                    "total_affected": 0,
                    "suggested_actions": [
                        "Check essential nutrient uptakes and blocked biomass precursors.",
                        "Confirm whether this model is meant to optimize growth "
                        "(pass check_growth=False for non-growth tissue models).",
                    ],
                }
            )
        elif assessment == "excessively_high_growth":
            issues.append(
                {
                    "id": "GROWTH_EXCESSIVE",
                    "priority": "P2_GROWTH_ATPM",
                    "severity": "high",
                    "title": "Predicted growth rate is biologically implausibly high",
                    "details": (
                        f"Optimal objective value is {growth_result['objective_value']:.6g} "
                        f"(above plausible limit {max_plausible_growth})."
                    ),
                    "affected_ids": [],
                    "total_affected": 0,
                    "suggested_actions": [
                        "Check for unresolved EGCs or unconstrained carbon uptake bounds.",
                        "Verify biomass stoichiometry units (mmol/gDW/h).",
                    ],
                }
            )

    zero_atpm = [
        m["id"]
        for m in growth_result["maintenance_reactions"]
        if not m["has_positive_lower_bound"]
    ]
    if zero_atpm:
        issues.append(
            {
                "id": "ATPM_ZERO_LOWER_BOUND",
                "priority": "P2_GROWTH_ATPM",
                "severity": "medium",
                "title": "ATP maintenance reaction has non-positive lower bound",
                "details": (
                    f"Maintenance reaction(s) {', '.join(zero_atpm)} have lower_bound <= 0, "
                    "which can disable required non-growth ATP maintenance."
                ),
                "affected_ids": zero_atpm[:max_items],
                "total_affected": len(zero_atpm),
                "suggested_actions": [
                    "Restore a biologically appropriate positive lower bound on ATPM.",
                ],
            }
        )

    # Priority 3: Annotation completeness
    for component in ("metabolites", "reactions", "genes"):
        comp_stats = annotation_result[component]
        if comp_stats["total"] > 0 and comp_stats["coverage"] < min_annotation_coverage:
            issues.append(
                {
                    "id": f"ANNOTATION_LOW_{component.upper()}",
                    "priority": "P3_ANNOTATION",
                    "severity": "low",
                    "title": f"Low {component} annotation coverage",
                    "details": (
                        f"{comp_stats['annotated']}/{comp_stats['total']} "
                        f"{component} annotated "
                        f"({comp_stats['coverage'] * 100:.1f}% < "
                        f"{min_annotation_coverage * 100:.0f}% target)."
                    ),
                    "affected_ids": comp_stats["missing_sample"],
                    "total_affected": comp_stats["missing_count"],
                    "suggested_actions": [
                        f"Add MIRIAM/SBO identifiers for unannotated {component}.",
                    ],
                }
            )

    issues.sort(key=lambda item: PRIORITY_RANK.get(item["priority"], 99))

    severities = {item["severity"] for item in issues}
    if "critical" in severities or "high" in severities:
        overall_status = "fail"
    elif severities:
        overall_status = "warning"
    else:
        overall_status = "pass"

    return {
        "model_id": model.id,
        "overall_status": overall_status,
        "issue_count": len(issues),
        "issues": issues,
        "metrics": {
            "egc": egc_result,
            "growth_and_atpm": growth_result,
            "annotations": annotation_result,
        },
    }


def compare_qc_reports(
    before: dict[str, Any],
    after: dict[str, Any],
    min_growth_ratio: float = 0.5,
) -> dict[str, Any]:
    """Compare before/after QC reports to verify whether edits fixed issues safely."""
    before_ids = {item["id"] for item in before.get("issues", [])}
    after_ids = {item["id"] for item in after.get("issues", [])}

    egc_before = bool(before["metrics"]["egc"]["egc_detected"])
    egc_after = bool(after["metrics"]["egc"]["egc_detected"])
    egc_resolved = (not egc_after) if egc_before else (not egc_after)

    growth_checked = bool(after["metrics"]["growth_and_atpm"]["growth_checked"])
    growth_before = before["metrics"]["growth_and_atpm"]["objective_value"]
    growth_after = after["metrics"]["growth_and_atpm"]["objective_value"]

    growth_ratio: float | None = None
    growth_preserved: bool | None = None
    if growth_checked:
        if growth_after is None:
            growth_preserved = False
        elif growth_before is None:
            growth_preserved = True
        elif growth_before > 0.0:
            growth_ratio = growth_after / growth_before
            growth_preserved = growth_ratio >= min_growth_ratio
        else:
            growth_preserved = growth_after >= growth_before

    resolved_issues = sorted(before_ids - after_ids)
    remaining_issues = sorted(before_ids & after_ids)
    new_regressions = sorted(after_ids - before_ids)

    passed = (not egc_after) and (growth_preserved is not False) and len(new_regressions) == 0

    return {
        "verdict": "accepted" if passed else "rejected",
        "egc_before": egc_before,
        "egc_after": egc_after,
        "egc_resolved": egc_resolved,
        "growth_before": growth_before,
        "growth_after": growth_after,
        "growth_ratio": round(growth_ratio, 6) if growth_ratio is not None else None,
        "growth_preserved": growth_preserved,
        "resolved_issues": resolved_issues,
        "remaining_issues": remaining_issues,
        "new_regressions": new_regressions,
    }


def _classify_memote_priority(test_id: str, title: str) -> tuple[str, str]:
    """Map a MEMOTE test ID/title to Dräger's priority hierarchy."""
    haystack = f"{test_id} {title}".lower()
    if any(k in haystack for k in ("energy", "cycle", "stoichiometric", "charge", "mass")):
        return "P1_EGC", "high"
    if any(k in haystack for k in ("growth", "biomass", "atp", "production", "feasible")):
        return "P2_GROWTH_ATPM", "high"
    if any(k in haystack for k in ("annotation", "miriam", "sbo", "identifier", "uniprot")):
        return "P3_ANNOTATION", "low"
    return "P4_GENERAL", "medium"


def parse_memote_report(report_data: dict[str, Any], max_items: int = 5) -> dict[str, Any]:
    """Convert a raw MEMOTE JSON dict into the unified, context-safe QC schema."""
    issues: list[dict[str, Any]] = []
    tests = report_data.get("tests", {})

    for test_id, test_info in tests.items():
        if not isinstance(test_info, dict):
            continue
        raw_result = str(test_info.get("result", "")).strip().lower()
        if raw_result not in {"failed", "warning", "error"}:
            continue

        title = str(test_info.get("title", test_id))
        priority, default_severity = _classify_memote_priority(test_id, title)
        severity = "medium" if raw_result == "warning" else default_severity

        raw_data = test_info.get("data", [])
        if isinstance(raw_data, list):
            affected_sample, total_affected = _truncate_ids(
                [str(item) for item in raw_data], max_items
            )
            truncation_note = (
                f"...and {total_affected - max_items} more items omitted to protect context."
                if total_affected > max_items
                else None
            )
        elif isinstance(raw_data, dict):
            keys = [str(k) for k in raw_data.keys()]
            affected_sample, total_affected = _truncate_ids(keys, max_items)
            truncation_note = (
                f"Dictionary with {total_affected} entries summarized by top-level keys."
            )
        else:
            affected_sample = []
            total_affected = 0
            truncation_note = None

        issue_entry: dict[str, Any] = {
            "id": str(test_id),
            "priority": priority,
            "severity": severity,
            "result": test_info.get("result"),
            "title": title,
            "details": str(test_info.get("summary", "No description provided.")),
            "metric": test_info.get("metric"),
            "affected_ids": affected_sample,
            "total_affected": total_affected,
        }
        if truncation_note:
            issue_entry["context_note"] = truncation_note
        issues.append(issue_entry)

    issues.sort(key=lambda item: PRIORITY_RANK.get(item["priority"], 99))
    overall_status = (
        "pass"
        if not issues
        else (
            "fail" if any(i["severity"] in {"critical", "high"} for i in issues) else "warning"
        )
    )

    return {
        "source": "memote_json",
        "overall_status": overall_status,
        "issue_count": len(issues),
        "issues": issues,
    }


def parse_memote_report_file(file_path: str | Path, max_items: int = 5) -> dict[str, Any]:
    """Load and parse a MEMOTE JSON file into the unified QC schema."""
    path = Path(file_path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            report_data = json.load(handle)
        return parse_memote_report(report_data, max_items=max_items)
    except FileNotFoundError:
        return {"error": f"Report not found at {path}."}
    except json.JSONDecodeError:
        return {"error": "Invalid JSON format in the MEMOTE report."}
    except Exception as exc:
        return {"error": f"Unexpected pipeline error: {exc}"}
