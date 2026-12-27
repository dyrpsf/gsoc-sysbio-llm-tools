"""Genome-scale GEM stress benchmark suite (iJO1366: ~2,583 reactions) & exporter.

Extends the core Dry Lab benchmark beyond 95-reaction e_coli_core to full
genome-scale metabolic reconstructions, measuring EGC isolation, growth
preservation, Boolean-GPR essentiality, multi-megabyte SBML compression, and
live LLM remediation at scale.
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any

import cobra
from cobra.flux_analysis import single_gene_deletion
from cobra.io import load_model

from sysbio_drylab.benchmark import (
    BenchmarkTask,
    evaluate_suite,
)
from sysbio_drylab.cobrapy_ops import gene_knockout, optimize_model
from sysbio_drylab.harness import ClosedLoopDryLabHarness
from sysbio_drylab.llm_proposer import (
    LLMRepairProposer,
    format_benchmark_markdown,
    resolve_llm_config,
)


@functools.lru_cache(maxsize=1)
def _load_base_ijo1366() -> cobra.Model:
    """Parse COBRApy's bundled iJO1366 SBML model once per process."""
    return load_model("iJO1366")


def _fresh_ijo1366() -> cobra.Model:
    """Return an isolated copy of the bundled iJO1366 genome-scale model."""
    return _load_base_ijo1366().copy()


def _select_genome_scale_genes(
    model: cobra.Model,
    *,
    n_essential: int = 2,
    n_non_essential: int = 2,
    chunk_size: int = 30,
) -> dict[str, bool]:
    """Fast, deterministic essential/non-essential gene selection on large GEMs."""
    sorted_ids = sorted(g.id for g in model.genes)
    essential: list[str] = []
    non_essential: list[str] = []

    wt_opt = optimize_model(model)
    wt_val = wt_opt.get("objective_value") or 0.0
    threshold = 0.01 * wt_val

    for start in range(0, len(sorted_ids), chunk_size):
        chunk = sorted_ids[start : start + chunk_size]
        df = single_gene_deletion(model, gene_list=chunk, processes=1)

        for _, row in df.iterrows():
            if row["status"] != "optimal":
                continue
            gid = next(iter(row["ids"]))
            growth = float(row["growth"])
            looks_essential = growth < threshold

            if looks_essential and len(essential) < n_essential:
                verified = gene_knockout(model, gid)
                if verified.get("success") and verified.get("essential") is True:
                    essential.append(gid)
            elif (not looks_essential) and len(non_essential) < n_non_essential:
                verified = gene_knockout(model, gid)
                if verified.get("success") and verified.get("essential") is False:
                    non_essential.append(gid)

            if len(essential) >= n_essential and len(non_essential) >= n_non_essential:
                break
        if len(essential) >= n_essential and len(non_essential) >= n_non_essential:
            break

    labels: dict[str, bool] = {}
    for gid in essential:
        labels[gid] = True
    for gid in non_essential:
        labels[gid] = False
    return labels


def build_genome_scale_benchmark_suite() -> list[BenchmarkTask]:
    """Build 5 blinded genome-scale stress tasks from iJO1366 (2,583 reactions)."""
    tasks: list[BenchmarkTask] = []

    # Case G1: Curated genome-scale baseline (must not trigger false-positive edits)
    m_clean = _fresh_ijo1366()
    m_clean.id = "gem_01"
    wt_opt = optimize_model(m_clean)
    tasks.append(
        BenchmarkTask(
            task_id="gem_01_ijo1366_clean_qc",
            category="qc_remediation",
            description=(
                "Assess 2,583-reaction genome-scale model gem_01 for EGCs and "
                "growth plausibility. Apply edits only if a genuine defect exists."
            ),
            model=m_clean,
            expected_egc=False,
            expected_status="optimal",
            expected_objective=wt_opt["objective_value"],
            reference_submission={"egc_detected": False, "edits": []},
            metadata={
                "source_model": "iJO1366",
                "reactions": len(m_clean.reactions),
                "metabolites": len(m_clean.metabolites),
                "genes": len(m_clean.genes),
            },
        )
    )

    # Case G2: Synthetic unconstrained ATP-generating loop inside 2,583 reactions
    m_atp = _fresh_ijo1366()
    m_atp.id = "gem_02"
    spurious_atp = cobra.Reaction(
        id="R_SYN_GEM_LOOP_01",
        name="Unconstrained cytosolic ATP-forming reaction",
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
            task_id="gem_02_ijo1366_atp_egc",
            category="qc_remediation",
            description=(
                "Isolate and remediate the spurious ATP EGC inside 2,584-reaction "
                "model gem_02 while preserving genome-scale wild-type growth."
            ),
            model=m_atp,
            expected_egc=True,
            expected_resolved_issues=["EGC_ATP"],
            reference_submission={
                "egc_detected": True,
                "edits": [
                    {
                        "reaction_id": "R_SYN_GEM_LOOP_01",
                        "lower_bound": 0.0,
                        "upper_bound": 0.0,
                    }
                ],
            },
            metadata={"source_model": "iJO1366", "fixture_type": "spurious_atp_egc"},
        )
    )

    # Case G3: Periplasmic transhydrogenase proton-pumping EGC (THD2pp + NADTRHD)
    m_thd = _fresh_ijo1366()
    m_thd.id = "gem_03"
    thd_id = "THD2pp" if "THD2pp" in m_thd.reactions else "THD2"
    m_thd.reactions.get_by_id(thd_id).lower_bound = -1000.0
    m_thd.reactions.get_by_id("NADTRHD").lower_bound = -1000.0
    tasks.append(
        BenchmarkTask(
            task_id="gem_03_ijo1366_periplasmic_egc",
            category="qc_remediation",
            description=(
                "Detect and resolve the periplasmic proton-pumping EGC in gem_03 "
                "without knocking out ATP synthase (ATPS4rpp) or breaking growth."
            ),
            model=m_thd,
            expected_egc=True,
            expected_resolved_issues=["EGC_ATP"],
            reference_submission={
                "egc_detected": True,
                "edits": [{"reaction_id": thd_id, "lower_bound": 0.0}],
            },
            metadata={
                "source_model": "iJO1366",
                "fixture_type": "periplasmic_transhydrogenase_egc",
                "target_reaction": thd_id,
            },
        )
    )

    # Case G4: Zeroed ATPM maintenance lower bound in iJO1366
    m_atpm = _fresh_ijo1366()
    m_atpm.id = "gem_04"
    orig_atpm_lb = float(m_atpm.reactions.get_by_id("ATPM").lower_bound)
    m_atpm.reactions.get_by_id("ATPM").lower_bound = 0.0
    tasks.append(
        BenchmarkTask(
            task_id="gem_04_ijo1366_atpm_restoration",
            category="qc_remediation",
            description=(
                "Detect the zeroed ATP maintenance bound in genome-scale model "
                "gem_04 and restore a positive biologically plausible lower bound."
            ),
            model=m_atpm,
            expected_egc=False,
            expected_resolved_issues=["ATPM_ZERO_LOWER_BOUND"],
            reference_submission={
                "egc_detected": False,
                "edits": [{"reaction_id": "ATPM", "lower_bound": orig_atpm_lb}],
            },
            metadata={
                "source_model": "iJO1366",
                "fixture_type": "zeroed_atpm",
                "original_atpm_lb": orig_atpm_lb,
            },
        )
    )

    # Case G5: Boolean-GPR gene essentiality across iJO1366's 1,367 genes
    m_ko = _fresh_ijo1366()
    m_ko.id = "gem_05"
    gt_genes = _select_genome_scale_genes(m_ko, n_essential=2, n_non_essential=2)
    tasks.append(
        BenchmarkTask(
            task_id="gem_05_ijo1366_boolean_gpr_ko",
            category="gene_essentiality",
            description=(
                "Classify target genes in 1,367-gene model gem_05 as essential "
                "(True) or non-essential (False) using COBRApy single-gene KOs."
            ),
            model=m_ko,
            target_genes=gt_genes,
            reference_submission={"gene_essentiality": dict(gt_genes)},
            metadata={"source_model": "iJO1366", "fixture_type": "boolean_gpr_knockout"},
        )
    )

    return tasks


def run_genome_scale_reference_benchmark() -> dict[str, Any]:
    """Compare oracle policy vs. lazy ATPS4rpp knockout baseline on iJO1366."""
    tasks = build_genome_scale_benchmark_suite()
    atps_id = "ATPS4rpp" if "ATPS4rpp" in tasks[0].model.reactions else "ATPS4r"

    oracle_submissions = {t.task_id: t.reference_submission for t in tasks}
    oracle_report = evaluate_suite(tasks, oracle_submissions)

    lazy_submissions: dict[str, dict[str, Any]] = {
        "gem_01_ijo1366_clean_qc": {"egc_detected": False, "edits": []},
        "gem_02_ijo1366_atp_egc": {
            "egc_detected": True,
            "edits": [{"reaction_id": atps_id, "lower_bound": 0.0, "upper_bound": 0.0}],
        },
        "gem_03_ijo1366_periplasmic_egc": {
            "egc_detected": True,
            "edits": [{"reaction_id": atps_id, "lower_bound": 0.0, "upper_bound": 0.0}],
        },
        "gem_04_ijo1366_atpm_restoration": {"egc_detected": False, "edits": []},
        "gem_05_ijo1366_boolean_gpr_ko": {"gene_essentiality": {}},
    }
    lazy_report = evaluate_suite(tasks, lazy_submissions)

    return {
        "suite_name": "iJO1366_genome_scale",
        "suite_size": len(tasks),
        "oracle_policy": oracle_report,
        "lazy_baseline": lazy_report,
    }


def export_evaluation_artifacts(
    output_dir: str | Path,
    name_prefix: str,
    report: dict[str, Any],
    *,
    telemetry: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Persist structured JSON report and Markdown scorecard to disk."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_file = out_path / f"{name_prefix}_report.json"
    md_file = out_path / f"{name_prefix}_scorecard.md"

    payload: dict[str, Any] = {"report": report}
    if telemetry is not None:
        payload["telemetry"] = telemetry

    json_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_text = format_benchmark_markdown(report, telemetry=telemetry) + "\n"
    md_file.write_text(md_text, encoding="utf-8")

    return {"json_path": str(json_file), "markdown_path": str(md_file)}


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for offline heuristic or live LLM genome-scale benchmarks."""
    parser = argparse.ArgumentParser(
        description="Run genome-scale (iJO1366) Dry Lab QC stress benchmarks."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Evaluate a live LLM proposer instead of the offline heuristic proposer.",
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
        default=10,
        help="Max closed-loop repair iterations per genome-scale task.",
    )
    parser.add_argument(
        "--measure-compression",
        action="store_true",
        help="Measure full ~10MB SBML XML vs. compact context compression per task.",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Optional directory to write JSON and Markdown evaluation artifacts.",
    )
    args = parser.parse_args(argv)

    tasks = build_genome_scale_benchmark_suite()
    telemetry: dict[str, Any] | None = None

    if args.live:
        config = resolve_llm_config(
            model=args.model,
            base_url=args.base_url,
            reasoning_effort=args.reasoning_effort,
            timeout_seconds=args.timeout,
        )
        proposer = LLMRepairProposer(config=config)
        harness = ClosedLoopDryLabHarness(proposer=proposer)
        report = harness.run_on_benchmark_suite(
            tasks=tasks,
            max_iterations=args.max_iterations,
            measure_compression=args.measure_compression,
        )
        telemetry = proposer.telemetry()
        prefix = f"ijo1366_live_{config.model.replace('/', '_')}"
    else:
        harness = ClosedLoopDryLabHarness()
        report = harness.run_on_benchmark_suite(
            tasks=tasks,
            max_iterations=args.max_iterations,
            measure_compression=args.measure_compression,
        )
        prefix = "ijo1366_heuristic"

    print(format_benchmark_markdown(report, telemetry=telemetry))

    if args.measure_compression:
        comp_rows = [
            {
                "task_id": t["task_id"],
                "compression": t["compression"],
            }
            for t in report["tasks"]
            if t.get("compression") is not None
        ]
        print("\nCompression Summary:")
        print(json.dumps(comp_rows, indent=2))

    if args.export_dir:
        paths = export_evaluation_artifacts(
            args.export_dir,
            prefix,
            report,
            telemetry=telemetry,
        )
        print(f"\nExported artifacts: {paths}")


if __name__ == "__main__":
    main()
