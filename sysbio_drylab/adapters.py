"""Stateful tool-adapter layer shared by FastMCP servers and agent harnesses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cobra

from sysbio_drylab.cobrapy_ops import (
    ModelRegistry,
    gene_knockout,
    get_model_stats,
    get_reaction_info,
    optimize_model,
    run_fva,
)
from sysbio_drylab.qc_feedback import (
    compare_qc_reports,
    detect_egcs,
    run_model_qc,
)


class CobrapyToolHandler:
    """Model-ID-based action space wrapping hardened COBRApy and QC operations."""

    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self.registry = registry if registry is not None else ModelRegistry()

    def _require_model(
        self, model_id: str
    ) -> tuple[cobra.Model | None, dict[str, Any] | None]:
        model = self.registry.get(model_id)
        if model is None:
            return None, {
                "success": False,
                "error": f"Model '{model_id}' not loaded. Call load_model first.",
            }
        return model, None

    def cached_model_count(self) -> int:
        """Return number of loaded models."""
        return self.registry.count()

    def list_cached_models(self) -> dict[str, Any]:
        """List metadata for all cached models."""
        return {
            "cached_models": self.registry.count(),
            "models": self.registry.list_models(),
        }

    def delete_cached_model(self, model_id: str) -> dict[str, Any]:
        """Remove a model from the cache."""
        if self.registry.delete(model_id):
            return {
                "success": True,
                "message": f"Model '{model_id}' removed from cache",
            }
        return {"success": False, "error": f"Model '{model_id}' not in cache"}

    def load_model(
        self, model_id: str, model_path: str | Path | None = None
    ) -> dict[str, Any]:
        """Load an SBML file or built-in COBRApy model into cache."""
        return self.registry.load(model_id=model_id, model_path=model_path)

    def get_model_stats(self, model_id: str) -> dict[str, Any]:
        """Return reaction, metabolite, gene, and objective summary statistics."""
        model, err = self._require_model(model_id)
        if err is not None:
            return err
        try:
            return get_model_stats(model)
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def optimize_model(self, model_id: str, flux_sample_size: int = 10) -> dict[str, Any]:
        """Run FBA optimization with strict 0.0 / non-optimal safety guards."""
        model, err = self._require_model(model_id)
        if err is not None:
            return err
        try:
            return optimize_model(model, flux_sample_size=flux_sample_size)
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def get_reaction_info(self, model_id: str, reaction_id: str) -> dict[str, Any]:
        """Return stoichiometry, bounds, and GPR metadata for a reaction."""
        model, err = self._require_model(model_id)
        if err is not None:
            return err
        try:
            return get_reaction_info(model, reaction_id)
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def run_fva(
        self,
        model_id: str,
        reaction_ids: list[str] | None = None,
        fraction_of_optimum: float = 1.0,
    ) -> dict[str, Any]:
        """Run Flux Variability Analysis on specified or default reactions."""
        model, err = self._require_model(model_id)
        if err is not None:
            return err
        try:
            return run_fva(
                model,
                reaction_ids=reaction_ids,
                fraction_of_optimum=fraction_of_optimum,
            )
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def gene_knockout(
        self,
        model_id: str,
        gene_id: str,
        essentiality_threshold: float = 0.01,
        check_growth: bool = True,
    ) -> dict[str, Any]:
        """Simulate a single-gene knockout without mutating the cached model."""
        model, err = self._require_model(model_id)
        if err is not None:
            return err
        try:
            return gene_knockout(
                model,
                gene_id=gene_id,
                essentiality_threshold=essentiality_threshold,
                check_growth=check_growth,
            )
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def detect_egcs(self, model_id: str, max_cycle_reactions: int = 10) -> dict[str, Any]:
        """Detect spurious energy-generating cycles on a cached model."""
        model, err = self._require_model(model_id)
        if err is not None:
            return err
        try:
            result = detect_egcs(model, max_cycle_reactions=max_cycle_reactions)
            return {"success": True, **result}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def run_model_qc(
        self,
        model_id: str,
        check_growth: bool = True,
        min_plausible_growth: float = 1e-4,
        max_plausible_growth: float = 5.0,
        min_annotation_coverage: float = 0.8,
        max_items: int = 5,
    ) -> dict[str, Any]:
        """Run prioritized EGC, growth/ATPM, and annotation QC checks."""
        model, err = self._require_model(model_id)
        if err is not None:
            return err
        try:
            report = run_model_qc(
                model,
                check_growth=check_growth,
                min_plausible_growth=min_plausible_growth,
                max_plausible_growth=max_plausible_growth,
                min_annotation_coverage=min_annotation_coverage,
                max_items=max_items,
            )
            return {"success": True, **report}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    @staticmethod
    def compare_qc(
        before: dict[str, Any],
        after: dict[str, Any],
        min_growth_ratio: float = 0.5,
    ) -> dict[str, Any]:
        """Compare before/after QC reports to verify whether model edits succeeded."""
        try:
            delta = compare_qc_reports(before, after, min_growth_ratio=min_growth_ratio)
            return {"success": True, **delta}
        except Exception as exc:
            return {"success": False, "error": str(exc)}
