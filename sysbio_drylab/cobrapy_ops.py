"""Pure-Python, framework-agnostic COBRApy operations for the Dry Lab."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cobra
from cobra.flux_analysis import flux_variability_analysis
from cobra.io import load_model, read_sbml_model


def safe_objective_value(solution: Any) -> float | None:
    """Return a finite float objective value only when optimization is optimal.

    Preserves valid 0.0 (normalizing -0.0 to 0.0) and returns None for missing,
    non-optimal, NaN, or infinite solutions.
    """
    if solution is None:
        return None
    if getattr(solution, "status", None) != "optimal":
        return None

    raw_value = getattr(solution, "objective_value", None)
    if raw_value is None:
        return None

    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(value):
        return None

    return 0.0 if value == 0.0 else value


class ModelRegistry:
    """In-memory registry for loaded COBRApy models (decoupled from any server)."""

    def __init__(self) -> None:
        self._models: dict[str, cobra.Model] = {}

    def load(self, model_id: str, model_path: str | Path | None = None) -> dict[str, Any]:
        """Load a model from an SBML path or built-in COBRApy model ID."""
        try:
            if model_path is not None:
                path = Path(model_path)
                if not path.exists():
                    return {"success": False, "error": f"Model file not found: {path}"}
                model = read_sbml_model(str(path))
            else:
                model = load_model(model_id)

            self._models[model_id] = model
            return {
                "success": True,
                "model_id": model_id,
                "model_name": model.name,
                "reactions": len(model.reactions),
                "metabolites": len(model.metabolites),
                "genes": len(model.genes),
                "compartments": list(model.compartments.keys()),
            }
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def register(self, model_id: str, model: cobra.Model) -> None:
        """Directly register an already-loaded cobra.Model instance."""
        self._models[model_id] = model

    def get(self, model_id: str) -> cobra.Model | None:
        """Retrieve a cached model by ID, or None if not loaded."""
        return self._models.get(model_id)

    def delete(self, model_id: str) -> bool:
        """Remove a model from the registry. Returns True if removed."""
        if model_id in self._models:
            del self._models[model_id]
            return True
        return False

    def list_models(self) -> list[dict[str, Any]]:
        """Return metadata for all currently cached models."""
        return [
            {
                "model_id": m_id,
                "name": model.name,
                "reactions": len(model.reactions),
                "metabolites": len(model.metabolites),
                "genes": len(model.genes),
            }
            for m_id, model in self._models.items()
        ]

    def count(self) -> int:
        """Return the number of cached models."""
        return len(self._models)


def get_model_stats(model: cobra.Model) -> dict[str, Any]:
    """Return structural summary statistics for a COBRApy model."""
    return {
        "success": True,
        "model_id": model.id,
        "model_name": model.name,
        "statistics": {
            "reactions": len(model.reactions),
            "metabolites": len(model.metabolites),
            "genes": len(model.genes),
            "compartments": len(model.compartments),
        },
        "compartments": list(model.compartments.keys()),
        "objective": str(model.objective.expression),
    }


def optimize_model(model: cobra.Model, flux_sample_size: int = 10) -> dict[str, Any]:
    """Run FBA optimization and safely report status, objective value, and sample fluxes."""
    solution = model.optimize()
    objective_value = safe_objective_value(solution)
    is_optimal = objective_value is not None

    fluxes_sample: dict[str, float] = {}
    if is_optimal and solution.fluxes is not None:
        for rxn_id, flux in list(solution.fluxes.items())[:flux_sample_size]:
            fval = float(flux)
            if math.isfinite(fval):
                fluxes_sample[rxn_id] = 0.0 if fval == 0.0 else fval

    return {
        "success": True,
        "status": solution.status,
        "is_optimal": is_optimal,
        "objective_value": objective_value,
        "fluxes_sample": fluxes_sample,
    }


def get_reaction_info(model: cobra.Model, reaction_id: str) -> dict[str, Any]:
    """Return bounds, stoichiometry, and GPR metadata for a single reaction."""
    try:
        reaction = model.reactions.get_by_id(reaction_id)
    except KeyError:
        return {"success": False, "error": f"Reaction '{reaction_id}' not found"}

    return {
        "success": True,
        "id": reaction.id,
        "name": reaction.name,
        "reaction": reaction.reaction,
        "subsystem": reaction.subsystem,
        "gene_reaction_rule": reaction.gene_reaction_rule,
        "bounds": {
            "lower": float(reaction.lower_bound),
            "upper": float(reaction.upper_bound),
        },
        "genes": [gene.id for gene in reaction.genes],
        "metabolites": {met.id: float(coeff) for met, coeff in reaction.metabolites.items()},
    }


def run_fva(
    model: cobra.Model,
    reaction_ids: list[str] | None = None,
    fraction_of_optimum: float = 1.0,
    default_limit: int = 10,
) -> dict[str, Any]:
    """Run Flux Variability Analysis with input and feasibility checks."""
    if reaction_ids is not None:
        missing = [rid for rid in reaction_ids if rid not in model.reactions]
        if missing:
            return {
                "success": False,
                "error": f"Reaction(s) not found: {', '.join(missing)}",
            }
        reactions = [model.reactions.get_by_id(rid) for rid in reaction_ids]
    else:
        reactions = list(model.reactions[:default_limit])

    base_solution = model.optimize()
    if safe_objective_value(base_solution) is None:
        return {
            "success": False,
            "error": (
                "Cannot run FVA because base optimization is not optimal "
                f"(status='{base_solution.status}')."
            ),
            "status": base_solution.status,
        }

    fva_df = flux_variability_analysis(
        model,
        reaction_list=reactions,
        fraction_of_optimum=fraction_of_optimum,
    )

    results: dict[str, dict[str, float | None]] = {}
    for rxn_id, row in fva_df.iterrows():
        min_val = float(row["minimum"])
        max_val = float(row["maximum"])
        results[str(rxn_id)] = {
            "minimum": (
                (0.0 if min_val == 0.0 else min_val) if math.isfinite(min_val) else None
            ),
            "maximum": (
                (0.0 if max_val == 0.0 else max_val) if math.isfinite(max_val) else None
            ),
        }

    return {
        "success": True,
        "reactions_analyzed": len(results),
        "results": results,
    }


def gene_knockout(
    model: cobra.Model,
    gene_id: str,
    essentiality_threshold: float = 0.01,
    check_growth: bool = True,
) -> dict[str, Any]:
    """Simulate a single-gene knockout without mutating the model outside its context.

    - Reports both wildtype_status and knockout_status.
    - Leaves growth reduction and essentiality as None whenever either solve is
      non-optimal or returns a non-finite objective value.
    - Leaves essential as None when check_growth=False (for non-growth models)
      or when wild-type growth is already <= 0.
    """
    if gene_id not in model.genes:
        return {"success": False, "error": f"Gene '{gene_id}' not found in model"}

    wt_solution = model.optimize()
    wt_growth = safe_objective_value(wt_solution)

    with model:
        gene = model.genes.get_by_id(gene_id)
        gene.knock_out()
        ko_solution = model.optimize()
        ko_growth = safe_objective_value(ko_solution)

    growth_reduction: float | None = None
    growth_reduction_percent: float | None = None
    if wt_growth is not None and ko_growth is not None:
        growth_reduction = wt_growth - ko_growth
        if wt_growth > 0.0:
            growth_reduction_percent = 100.0 * growth_reduction / wt_growth

    essential: bool | None = None
    if check_growth and wt_growth is not None and ko_growth is not None and wt_growth > 0.0:
        essential = ko_growth < essentiality_threshold

    return {
        "success": True,
        "gene_id": gene_id,
        "growth_checked": check_growth,
        "wildtype_status": wt_solution.status,
        "wildtype_growth": wt_growth,
        "knockout_status": ko_solution.status,
        "knockout_growth": ko_growth,
        "growth_reduction": growth_reduction,
        "growth_reduction_percent": growth_reduction_percent,
        "essential": essential,
    }
