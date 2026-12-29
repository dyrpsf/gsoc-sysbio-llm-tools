"""End-to-end SBML/JSON model remediation pipeline and compound draft stress suite.

Loads external metabolic models (.xml, .sbml, .xml.gz, .json), executes the
closed-loop Dry Lab harness (offline heuristic or live LLM), saves the repaired
model without mutating the input file, and emits a verifiable bound-diff audit.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cobra
from cobra.io import (
    load_json_model,
    load_model,
    read_sbml_model,
    save_json_model,
    write_sbml_model,
)

from sysbio_drylab.benchmark import BenchmarkTask
from sysbio_drylab.genome_scale import _fresh_ijo1366
from sysbio_drylab.harness import ClosedLoopDryLabHarness, EditProposer
from sysbio_drylab.llm_proposer import (
    LLMRepairProposer,
    export_evaluation_artifacts,
    format_benchmark_markdown,
    resolve_llm_config,
)


def load_metabolic_model(path: str | Path) -> cobra.Model:
    """Load a COBRApy model from .xml, .sbml, .xml.gz, or .json."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Metabolic model file not found: {file_path}")

    lower_name = file_path.name.lower()
    if lower_name.endswith(".json"):
        return load_json_model(str(file_path))

    if lower_name.endswith(".gz"):
        with tempfile.TemporaryDirectory() as tmp_dir:
            unpacked = Path(tmp_dir) / file_path.stem
            with gzip.open(file_path, "rb") as src, unpacked.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if unpacked.suffix.lower() == ".json":
                return load_json_model(str(unpacked))
            return read_sbml_model(str(unpacked))

    return read_sbml_model(str(file_path))


def save_metabolic_model(model: cobra.Model, path: str | Path) -> Path:
    """Save a COBRApy model to .xml, .sbml, .xml.gz, or .json."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lower_name = out_path.name.lower()

    if lower_name.endswith(".json"):
        save_json_model(model, str(out_path))
        return out_path

    if lower_name.endswith(".gz"):
        with tempfile.TemporaryDirectory() as tmp_dir:
            unpacked = Path(tmp_dir) / out_path.stem
            if unpacked.suffix.lower() == ".json":
                save_json_model(model, str(unpacked))
            else:
                write_sbml_model(model, str(unpacked))
            with unpacked.open("rb") as src, gzip.open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        return out_path

    write_sbml_model(model, str(out_path))
    return out_path


def compute_reaction_bound_diff(
    original: cobra.Model,
    remediated: cobra.Model,
) -> list[dict[str, Any]]:
    """Return a deterministic list of reactions whose bounds changed."""
    diffs: list[dict[str, Any]] = []
    for rxn in remediated.reactions:
        if rxn.id not in original.reactions:
            continue
        orig_rxn = original.reactions.get_by_id(rxn.id)
        before = (float(orig_rxn.lower_bound), float(orig_rxn.upper_bound))
        after = (float(rxn.lower_bound), float(rxn.upper_bound))
        if before != after:
            diffs.append(
                {
                    "reaction_id": rxn.id,
                    "reaction": rxn.reaction,
                    "before_bounds": list(before),
                    "after_bounds": list(after),
                }
            )
    return diffs


def remediate_sbml_file(
    input_path: str | Path,
    *,
    output_path: str | Path | None = None,
    report_path: str | Path | None = None,
    proposer: EditProposer | None = None,
    check_growth: bool = True,
    min_growth_ratio: float = 0.5,
    max_iterations: int = 12,
    measure_compression: bool = True,
) -> dict[str, Any]:
    """Load, QC-remediate, diff, and optionally persist any SBML/JSON model file."""
    src_path = Path(input_path)
    original_model = load_metabolic_model(src_path)

    harness = ClosedLoopDryLabHarness(proposer=proposer)
    run_res = harness.run(
        original_model,
        check_growth=check_growth,
        min_growth_ratio=min_growth_ratio,
        max_iterations=max_iterations,
        measure_compression=measure_compression,
    )

    remediated_model: cobra.Model = run_res["remediated_model"]
    bound_diff = compute_reaction_bound_diff(original_model, remediated_model)

    saved_model_path: str | None = None
    if output_path is not None:
        saved_model_path = str(save_metabolic_model(remediated_model, output_path))

    before_growth = run_res["baseline_qc"]["metrics"]["growth_and_atpm"]
    after_growth = run_res["final_qc"]["metrics"]["growth_and_atpm"]

    audit: dict[str, Any] = {
        "input_path": str(src_path),
        "output_path": saved_model_path,
        "model_id": original_model.id,
        "model_stats": {
            "reactions": len(original_model.reactions),
            "metabolites": len(original_model.metabolites),
            "genes": len(original_model.genes),
        },
        "status": run_res["status"],
        "iterations": run_res["iterations"],
        "egc_detected_initial": run_res["egc_detected_initial"],
        "egc_detected_final": run_res["egc_detected_final"],
        "growth_before": before_growth.get("objective_value"),
        "growth_after": after_growth.get("objective_value"),
        "issues_before": [i["id"] for i in run_res["baseline_qc"]["issues"]],
        "issues_after": [i["id"] for i in run_res["final_qc"]["issues"]],
        "accepted_edits": run_res["accepted_edits"],
        "rejected_attempts": run_res["rejected_attempts"],
        "bound_diff": bound_diff,
        "compression": run_res["compression"],
        "elapsed_seconds": run_res["elapsed_seconds"],
    }

    if report_path is not None:
        rep_file = Path(report_path)
        rep_file.parent.mkdir(parents=True, exist_ok=True)
        rep_file.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        audit["report_path"] = str(rep_file)

    return audit


def _inject_compound_draft_defects(model: cobra.Model) -> dict[str, Any]:
    """Inject triple simultaneous defects typical of uncurated draft reconstructions."""
    spurious_atp = cobra.Reaction(
        id="R_SYN_DRAFT_ATP",
        name="Uncurated draft cytosolic ATP-forming loop",
        lower_bound=0.0,
        upper_bound=1000.0,
    )
    spurious_atp.add_metabolites(
        {
            model.metabolites.get_by_id("adp_c"): -1.0,
            model.metabolites.get_by_id("pi_c"): -1.0,
            model.metabolites.get_by_id("h_c"): -1.0,
            model.metabolites.get_by_id("atp_c"): 1.0,
            model.metabolites.get_by_id("h2o_c"): 1.0,
        }
    )
    model.add_reactions([spurious_atp])

    thd_id = "THD2pp" if "THD2pp" in model.reactions else "THD2"
    model.reactions.get_by_id(thd_id).lower_bound = -1000.0
    model.reactions.get_by_id("NADTRHD").lower_bound = -1000.0

    orig_atpm_lb = float(model.reactions.get_by_id("ATPM").lower_bound)
    model.reactions.get_by_id("ATPM").lower_bound = 0.0

    return {"thd_id": thd_id, "orig_atpm_lb": orig_atpm_lb}


def build_compound_draft_benchmark_suite() -> list[BenchmarkTask]:
    """Build 2 multi-defect draft tasks requiring sequential P1 -> P1 -> P2 fixes."""
    tasks: list[BenchmarkTask] = []

    # Draft 01: e_coli_core with 3 simultaneous defects (2 redundant EGCs + ATPM=0)
    m_core = load_model("textbook").copy()
    m_core.id = "draft_01"
    core_meta = _inject_compound_draft_defects(m_core)
    tasks.append(
        BenchmarkTask(
            task_id="draft_01_ecoli_core_compound",
            category="qc_remediation",
            description=(
                "Remediate all simultaneous defects in uncurated draft_01 "
                "(redundant ATP + proton-pumping EGCs and zeroed ATPM) while "
                "preserving wild-type growth."
            ),
            model=m_core,
            expected_egc=True,
            expected_resolved_issues=[
                "EGC_ATP",
                "EGC_PROTON",
                "ATPM_ZERO_LOWER_BOUND",
            ],
            reference_submission={
                "egc_detected": True,
                "edits": [
                    {
                        "reaction_id": "R_SYN_DRAFT_ATP",
                        "lower_bound": 0.0,
                        "upper_bound": 0.0,
                    },
                    {"reaction_id": core_meta["thd_id"], "lower_bound": 0.0},
                    {"reaction_id": "ATPM", "lower_bound": core_meta["orig_atpm_lb"]},
                ],
            },
            metadata={"source_model": "e_coli_core", **core_meta},
        )
    )

    # Draft 02: 2,583-reaction iJO1366 with 3 simultaneous defects
    m_gem = _fresh_ijo1366()
    m_gem.id = "draft_02"
    gem_meta = _inject_compound_draft_defects(m_gem)
    tasks.append(
        BenchmarkTask(
            task_id="draft_02_ijo1366_compound",
            category="qc_remediation",
            description=(
                "Remediate simultaneous shadowed ATP/periplasmic EGCs and zeroed "
                "ATPM in 2,584-reaction uncurated draft_02 without breaking growth."
            ),
            model=m_gem,
            expected_egc=True,
            expected_resolved_issues=["EGC_ATP", "ATPM_ZERO_LOWER_BOUND"],
            reference_submission={
                "egc_detected": True,
                "edits": [
                    {
                        "reaction_id": "R_SYN_DRAFT_ATP",
                        "lower_bound": 0.0,
                        "upper_bound": 0.0,
                    },
                    {"reaction_id": gem_meta["thd_id"], "lower_bound": 0.0},
                    {"reaction_id": "ATPM", "lower_bound": gem_meta["orig_atpm_lb"]},
                ],
            },
            metadata={"source_model": "iJO1366", **gem_meta},
        )
    )

    return tasks


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for single-file SBML remediation or compound draft evaluation."""
    parser = argparse.ArgumentParser(
        description="Remediate external SBML/JSON models or run compound draft benchmarks."
    )
    parser.add_argument(
        "--input",
        dest="input_path",
        default=None,
        help="Path to an input metabolic model (.xml, .sbml, .xml.gz, .json).",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        default=None,
        help="Optional output path to save the remediated model.",
    )
    parser.add_argument(
        "--report-out",
        dest="report_path",
        default=None,
        help="Optional JSON path to save the remediation audit and bound diff.",
    )
    parser.add_argument(
        "--non-growth",
        action="store_true",
        help="Disable bacterial growth plausibility checks (for tissue/non-growth models).",
    )
    parser.add_argument(
        "--compound-suite",
        action="store_true",
        help="Run the multi-defect compound draft benchmark suite (e_coli_core + iJO1366).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live LLMRepairProposer instead of the offline heuristic proposer.",
    )
    parser.add_argument("--model", default=None, help="Override LLM model name.")
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compat base URL.")
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["minimal", "low", "medium", "high"],
        help="Optional reasoning_effort for thinking models.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="HTTP timeout per LLM call in seconds.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=12,
        help="Max closed-loop repair iterations.",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Optional directory to export JSON/Markdown scorecards (--compound-suite).",
    )
    args = parser.parse_args(argv)

    proposer: LLMRepairProposer | None = None
    if args.live:
        config = resolve_llm_config(
            model=args.model,
            base_url=args.base_url,
            reasoning_effort=args.reasoning_effort,
            timeout_seconds=args.timeout,
        )
        proposer = LLMRepairProposer(config=config)

    if args.input_path:
        audit = remediate_sbml_file(
            args.input_path,
            output_path=args.output_path,
            report_path=args.report_path,
            proposer=proposer,
            check_growth=not args.non_growth,
            max_iterations=args.max_iterations,
        )
        if proposer is not None:
            audit["telemetry"] = proposer.telemetry()
        print(json.dumps(audit, indent=2))
        return

    if args.compound_suite:
        tasks = build_compound_draft_benchmark_suite()
        harness = ClosedLoopDryLabHarness(proposer=proposer)
        report = harness.run_on_benchmark_suite(
            tasks=tasks,
            max_iterations=args.max_iterations,
            measure_compression=False,
        )
        telemetry = proposer.telemetry() if proposer is not None else None
        print(format_benchmark_markdown(report, telemetry=telemetry))

        if args.export_dir:
            prefix = (
                f"compound_draft_live_{proposer.config.model.replace('/', '_')}"
                if proposer is not None
                else "compound_draft_heuristic"
            )
            paths = export_evaluation_artifacts(
                args.export_dir,
                prefix,
                report,
                telemetry=telemetry,
            )
            print(f"\nExported artifacts: {paths}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
