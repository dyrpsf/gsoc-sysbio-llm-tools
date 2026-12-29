"""Framework-agnostic Dry Lab modules for mechanistic metabolic modeling."""

from sysbio_drylab.memote_parser import (
    PRIORITY_RANK,
    parse_memote_report,
    parse_memote_report_file,
)

__all__ = [
    "PRIORITY_RANK",
    "parse_memote_report",
    "parse_memote_report_file",
]

try:
    from sysbio_drylab.adapters import CobrapyToolHandler as CobrapyToolHandler
    from sysbio_drylab.benchmark import BenchmarkTask as BenchmarkTask
    from sysbio_drylab.benchmark import apply_reaction_edits as apply_reaction_edits
    from sysbio_drylab.benchmark import (
        build_default_benchmark_suite as build_default_benchmark_suite,
    )
    from sysbio_drylab.benchmark import evaluate_suite as evaluate_suite
    from sysbio_drylab.benchmark import grade_task_submission as grade_task_submission
    from sysbio_drylab.benchmark import load_sbml_benchmark_task as load_sbml_benchmark_task
    from sysbio_drylab.benchmark import run_reference_benchmark as run_reference_benchmark
    from sysbio_drylab.cobrapy_ops import ModelRegistry as ModelRegistry
    from sysbio_drylab.cobrapy_ops import gene_knockout as gene_knockout
    from sysbio_drylab.cobrapy_ops import get_model_stats as get_model_stats
    from sysbio_drylab.cobrapy_ops import get_reaction_info as get_reaction_info
    from sysbio_drylab.cobrapy_ops import optimize_model as optimize_model
    from sysbio_drylab.cobrapy_ops import run_fva as run_fva
    from sysbio_drylab.cobrapy_ops import safe_objective_value as safe_objective_value
    from sysbio_drylab.genome_scale import (
        build_genome_scale_benchmark_suite as build_genome_scale_benchmark_suite,
    )
    from sysbio_drylab.genome_scale import (
        export_evaluation_artifacts as export_evaluation_artifacts,
    )
    from sysbio_drylab.genome_scale import (
        run_genome_scale_reference_benchmark as run_genome_scale_reference_benchmark,
    )
    from sysbio_drylab.harness import ClosedLoopDryLabHarness as ClosedLoopDryLabHarness
    from sysbio_drylab.harness import HeuristicRepairProposer as HeuristicRepairProposer
    from sysbio_drylab.harness import WorldModelState as WorldModelState
    from sysbio_drylab.harness import (
        measure_context_compression as measure_context_compression,
    )
    from sysbio_drylab.harness import (
        serialize_reactions_compact as serialize_reactions_compact,
    )
    from sysbio_drylab.llm_proposer import LLMConfig as LLMConfig
    from sysbio_drylab.llm_proposer import LLMRepairProposer as LLMRepairProposer
    from sysbio_drylab.llm_proposer import build_repair_prompt as build_repair_prompt
    from sysbio_drylab.llm_proposer import (
        format_benchmark_markdown as format_benchmark_markdown,
    )
    from sysbio_drylab.llm_proposer import (
        parse_llm_edits_response as parse_llm_edits_response,
    )
    from sysbio_drylab.llm_proposer import resolve_llm_config as resolve_llm_config
    from sysbio_drylab.qc_feedback import check_annotations as check_annotations
    from sysbio_drylab.qc_feedback import check_growth_and_atpm as check_growth_and_atpm
    from sysbio_drylab.qc_feedback import compare_qc_reports as compare_qc_reports
    from sysbio_drylab.qc_feedback import detect_egcs as detect_egcs
    from sysbio_drylab.qc_feedback import run_model_qc as run_model_qc
    from sysbio_drylab.remediate import (
        build_compound_draft_benchmark_suite as build_compound_draft_benchmark_suite,
    )
    from sysbio_drylab.remediate import (
        compute_reaction_bound_diff as compute_reaction_bound_diff,
    )
    from sysbio_drylab.remediate import load_metabolic_model as load_metabolic_model
    from sysbio_drylab.remediate import remediate_sbml_file as remediate_sbml_file
    from sysbio_drylab.remediate import save_metabolic_model as save_metabolic_model
except ModuleNotFoundError as exc:
    if exc.name not in {
        "cobra",
        "sysbio_drylab.adapters",
        "sysbio_drylab.benchmark",
        "sysbio_drylab.cobrapy_ops",
        "sysbio_drylab.genome_scale",
        "sysbio_drylab.harness",
        "sysbio_drylab.llm_proposer",
        "sysbio_drylab.qc_feedback",
        "sysbio_drylab.remediate",
    }:
        raise
else:
    __all__ += [
        "BenchmarkTask",
        "apply_reaction_edits",
        "build_default_benchmark_suite",
        "evaluate_suite",
        "ClosedLoopDryLabHarness",
        "HeuristicRepairProposer",
        "WorldModelState",
        "measure_context_compression",
        "serialize_reactions_compact",
        "grade_task_submission",
        "load_sbml_benchmark_task",
        "run_reference_benchmark",
        "CobrapyToolHandler",
        "ModelRegistry",
        "check_annotations",
        "check_growth_and_atpm",
        "compare_qc_reports",
        "detect_egcs",
        "gene_knockout",
        "get_model_stats",
        "get_reaction_info",
        "optimize_model",
        "run_fva",
        "run_model_qc",
        "safe_objective_value",
        "LLMConfig",
        "LLMRepairProposer",
        "build_repair_prompt",
        "format_benchmark_markdown",
        "parse_llm_edits_response",
        "resolve_llm_config",
        "build_genome_scale_benchmark_suite",
        "export_evaluation_artifacts",
        "run_genome_scale_reference_benchmark",
        "build_compound_draft_benchmark_suite",
        "compute_reaction_bound_diff",
        "load_metabolic_model",
        "remediate_sbml_file",
        "save_metabolic_model",
    ]
