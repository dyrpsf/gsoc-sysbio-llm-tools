"""Regression and integration tests for sysbio_drylab.cobrapy_ops."""

from __future__ import annotations

from types import SimpleNamespace

import cobra
import pytest

from sysbio_drylab.cobrapy_ops import (
    ModelRegistry,
    gene_knockout,
    get_model_stats,
    get_reaction_info,
    optimize_model,
    run_fva,
    safe_objective_value,
)


def _make_minimal_model() -> cobra.Model:
    """Build a tiny deterministic network with one essential and one redundant gene.

    Network:
      EX_A (lb=-10) -> A_c
      R_ess (G_ess): A_c -> B_c
      R_alt1 (G_alt1): B_c -> C_c
      R_alt2 (G_alt2): B_c -> C_c
      BIOMASS (objective): C_c ->
    """
    model = cobra.Model("minimal_test_model")

    a_c = cobra.Metabolite("A_c", compartment="c")
    b_c = cobra.Metabolite("B_c", compartment="c")
    c_c = cobra.Metabolite("C_c", compartment="c")

    ex_a = cobra.Reaction("EX_A", lower_bound=-10.0, upper_bound=1000.0)
    ex_a.add_metabolites({a_c: -1.0})

    r_ess = cobra.Reaction("R_ess", lower_bound=0.0, upper_bound=1000.0)
    r_ess.add_metabolites({a_c: -1.0, b_c: 1.0})
    r_ess.gene_reaction_rule = "G_ess"

    r_alt1 = cobra.Reaction("R_alt1", lower_bound=0.0, upper_bound=1000.0)
    r_alt1.add_metabolites({b_c: -1.0, c_c: 1.0})
    r_alt1.gene_reaction_rule = "G_alt1"

    r_alt2 = cobra.Reaction("R_alt2", lower_bound=0.0, upper_bound=1000.0)
    r_alt2.add_metabolites({b_c: -1.0, c_c: 1.0})
    r_alt2.gene_reaction_rule = "G_alt2"

    biomass = cobra.Reaction("BIOMASS", lower_bound=0.0, upper_bound=1000.0)
    biomass.add_metabolites({c_c: -1.0})

    model.add_reactions([ex_a, r_ess, r_alt1, r_alt2, biomass])
    model.objective = "BIOMASS"
    return model


class TestSafeObjectiveValue:
    @pytest.mark.parametrize(
        ("raw_val", "expected"),
        [
            (0.0, 0.0),
            (-0.0, 0.0),
            (0.873922, 0.873922),
            (-2.5, -2.5),
            (None, None),
            (float("nan"), None),
            (float("inf"), None),
            (float("-inf"), None),
            ("not-a-number", None),
        ],
    )
    def test_optimal_values_and_non_finite_guards(self, raw_val, expected):
        sol = SimpleNamespace(status="optimal", objective_value=raw_val)
        result = safe_objective_value(sol)
        if expected is None:
            assert result is None
        else:
            assert result == pytest.approx(expected)
            assert isinstance(result, float)

    @pytest.mark.parametrize("status", ["infeasible", "unbounded", "time_limit", None])
    def test_non_optimal_status_returns_none(self, status):
        sol = SimpleNamespace(status=status, objective_value=0.87)
        assert safe_objective_value(sol) is None

    def test_none_solution_returns_none(self):
        assert safe_objective_value(None) is None


class TestOptimizeModel:
    def test_optimal_positive_growth(self):
        model = _make_minimal_model()
        res = optimize_model(model)
        assert res["success"] is True
        assert res["status"] == "optimal"
        assert res["is_optimal"] is True
        assert res["objective_value"] == pytest.approx(10.0)
        assert res["fluxes_sample"]["BIOMASS"] == pytest.approx(10.0)

    def test_valid_zero_growth_is_preserved_not_none(self):
        model = _make_minimal_model()
        model.reactions.get_by_id("EX_A").lower_bound = 0.0
        res = optimize_model(model)
        assert res["status"] == "optimal"
        assert res["is_optimal"] is True
        assert res["objective_value"] == 0.0
        assert res["objective_value"] is not None

    def test_infeasible_model_returns_none_and_empty_fluxes(self):
        model = _make_minimal_model()
        model.reactions.get_by_id("BIOMASS").lower_bound = 50.0
        res = optimize_model(model)
        assert res["status"] == "infeasible"
        assert res["is_optimal"] is False
        assert res["objective_value"] is None
        assert res["fluxes_sample"] == {}


class TestGeneKnockout:
    def test_essential_gene_preserves_zero_ko_growth(self):
        model = _make_minimal_model()
        res = gene_knockout(model, "G_ess")
        assert res["success"] is True
        assert res["wildtype_status"] == "optimal"
        assert res["knockout_status"] == "optimal"
        assert res["wildtype_growth"] == pytest.approx(10.0)
        assert res["knockout_growth"] == 0.0
        assert res["growth_reduction"] == pytest.approx(10.0)
        assert res["growth_reduction_percent"] == pytest.approx(100.0)
        assert res["essential"] is True
        # Ensure context manager restored the model cleanly
        assert optimize_model(model)["objective_value"] == pytest.approx(10.0)

    def test_redundant_gene_is_not_essential(self):
        model = _make_minimal_model()
        res = gene_knockout(model, "G_alt1")
        assert res["success"] is True
        assert res["knockout_growth"] == pytest.approx(10.0)
        assert res["growth_reduction"] == pytest.approx(0.0)
        assert res["growth_reduction_percent"] == pytest.approx(0.0)
        assert res["essential"] is False

    def test_infeasible_knockout_does_not_report_zero_growth_or_essentiality(self):
        model = _make_minimal_model()
        # Feasible for WT (10.0 >= 1.0), infeasible when G_ess is knocked out
        model.reactions.get_by_id("BIOMASS").lower_bound = 1.0
        res = gene_knockout(model, "G_ess")
        assert res["success"] is True
        assert res["wildtype_status"] == "optimal"
        assert res["wildtype_growth"] == pytest.approx(10.0)
        assert res["knockout_status"] == "infeasible"
        assert res["knockout_growth"] is None
        assert res["growth_reduction"] is None
        assert res["growth_reduction_percent"] is None
        assert res["essential"] is None

    def test_infeasible_wildtype_skips_reduction_and_essentiality(self):
        model = _make_minimal_model()
        model.reactions.get_by_id("BIOMASS").lower_bound = 50.0
        res = gene_knockout(model, "G_alt1")
        assert res["wildtype_status"] == "infeasible"
        assert res["wildtype_growth"] is None
        assert res["knockout_growth"] is None
        assert res["growth_reduction"] is None
        assert res["growth_reduction_percent"] is None
        assert res["essential"] is None

    def test_zero_growth_wildtype_does_not_falsely_mark_gene_essential(self):
        model = _make_minimal_model()
        model.reactions.get_by_id("EX_A").lower_bound = 0.0
        res = gene_knockout(model, "G_alt1")
        assert res["wildtype_growth"] == 0.0
        assert res["knockout_growth"] == 0.0
        assert res["growth_reduction"] == 0.0
        assert res["growth_reduction_percent"] is None
        assert res["essential"] is None

    def test_non_growth_model_flag_disables_essentiality_call(self):
        model = _make_minimal_model()
        res = gene_knockout(model, "G_ess", check_growth=False)
        assert res["growth_checked"] is False
        assert res["knockout_growth"] == 0.0
        assert res["essential"] is None

    def test_missing_gene_returns_error(self):
        model = _make_minimal_model()
        res = gene_knockout(model, "NO_SUCH_GENE")
        assert res["success"] is False
        assert "not found" in res["error"]


class TestOtherOperationsAndTextbookIntegration:
    def test_stats_reaction_info_and_fva(self):
        model = _make_minimal_model()
        stats = get_model_stats(model)
        assert stats["statistics"]["reactions"] == 5
        assert stats["statistics"]["genes"] == 3

        rxn = get_reaction_info(model, "R_ess")
        assert rxn["success"] is True
        assert rxn["gene_reaction_rule"] == "G_ess"

        missing_rxn = get_reaction_info(model, "UNKNOWN_RXN")
        assert missing_rxn["success"] is False

        fva = run_fva(model, reaction_ids=["R_ess", "R_alt1"])
        assert fva["success"] is True
        assert fva["results"]["R_ess"]["minimum"] == pytest.approx(10.0)
        assert fva["results"]["R_alt1"]["minimum"] == pytest.approx(0.0)
        assert fva["results"]["R_alt1"]["maximum"] == pytest.approx(10.0)

    def test_fva_on_infeasible_model_returns_clean_error(self):
        model = _make_minimal_model()
        model.reactions.get_by_id("BIOMASS").lower_bound = 50.0
        fva = run_fva(model, reaction_ids=["R_ess"])
        assert fva["success"] is False
        assert fva["status"] == "infeasible"

    def test_registry_loads_builtin_textbook_model(self):
        registry = ModelRegistry()
        loaded = registry.load("textbook")
        assert loaded["success"] is True
        assert registry.count() == 1

        model = registry.get("textbook")
        assert model is not None
        opt = optimize_model(model)
        assert opt["status"] == "optimal"
        assert opt["objective_value"] == pytest.approx(0.873922, rel=1e-3)

        assert registry.delete("textbook") is True
        assert registry.count() == 0
