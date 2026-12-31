"""Tests for sysbio_drylab.qc_feedback."""

from __future__ import annotations

import cobra
import pytest
from cobra.io import load_model

from sysbio_drylab.qc_feedback import (
    compare_qc_reports,
    detect_egcs,
    parse_memote_report,
    parse_memote_report_file,
    run_model_qc,
)


def _make_atp_toy_model(*, with_egc: bool = False, atpm_lb: float = 1.0) -> cobra.Model:
    """Create a small model with ATP metabolism, ATPM, and optional free-ATP EGC."""
    model = cobra.Model("toy_atp_model")

    glc_c = cobra.Metabolite("glc_c", compartment="c")
    atp_c = cobra.Metabolite("atp_c", compartment="c")
    adp_c = cobra.Metabolite("adp_c", compartment="c")
    pi_c = cobra.Metabolite("pi_c", compartment="c")
    h2o_c = cobra.Metabolite("h2o_c", compartment="c")
    h_c = cobra.Metabolite("h_c", compartment="c")

    for met in (glc_c, atp_c, adp_c, pi_c, h2o_c, h_c):
        met.annotation = {"bigg.metabolite": met.id}

    ex_glc = cobra.Reaction("EX_glc_c", lower_bound=-10.0, upper_bound=1000.0)
    ex_glc.add_metabolites({glc_c: -1.0})
    ex_glc.annotation = {"sbo": "SBO:0000627"}

    glycolysis = cobra.Reaction("GLYCOLYSIS", lower_bound=0.0, upper_bound=1000.0)
    glycolysis.add_metabolites(
        {glc_c: -1.0, adp_c: -2.0, pi_c: -2.0, h_c: -2.0, atp_c: 2.0, h2o_c: 2.0}
    )
    glycolysis.annotation = {"sbo": "SBO:0000176"}

    atpm = cobra.Reaction(
        "ATPM", name="ATP maintenance", lower_bound=atpm_lb, upper_bound=1000.0
    )
    atpm.add_metabolites({atp_c: -1.0, h2o_c: -1.0, adp_c: 1.0, pi_c: 1.0, h_c: 1.0})
    atpm.annotation = {"sbo": "SBO:0000176"}

    biomass = cobra.Reaction("BIOMASS", lower_bound=0.0, upper_bound=1000.0)
    biomass.add_metabolites({atp_c: -10.0, h2o_c: -10.0, adp_c: 10.0, pi_c: 10.0, h_c: 10.0})
    biomass.annotation = {"sbo": "SBO:0000629"}

    rxns = [ex_glc, glycolysis, atpm, biomass]
    if with_egc:
        spurious = cobra.Reaction("R_SPURIOUS_ATP", lower_bound=0.0, upper_bound=1000.0)
        spurious.add_metabolites({adp_c: -1.0, pi_c: -1.0, h_c: -1.0, atp_c: 1.0, h2o_c: 1.0})
        spurious.annotation = {"sbo": "SBO:0000176"}
        rxns.append(spurious)

    model.add_reactions(rxns)
    model.objective = "BIOMASS"
    return model


class TestEGCDetection:
    def test_clean_toy_model_has_no_egc_and_is_not_mutated(self):
        model = _make_atp_toy_model(with_egc=False, atpm_lb=1.0)
        rxn_count_before = len(model.reactions)
        ex_lb_before = model.reactions.get_by_id("EX_glc_c").lower_bound
        atpm_lb_before = model.reactions.get_by_id("ATPM").lower_bound

        egc = detect_egcs(model)

        assert egc["egc_detected"] is False
        assert egc["detected_count"] == 0
        assert egc["relaxed_maintenance_bounds"] == {"ATPM": 1.0}
        # Verify complete rollback
        assert len(model.reactions) == rxn_count_before
        assert model.reactions.get_by_id("EX_glc_c").lower_bound == ex_lb_before
        assert model.reactions.get_by_id("ATPM").lower_bound == atpm_lb_before
        assert str(model.objective.expression).find("BIOMASS") != -1

    def test_spurious_atp_egc_is_detected_with_cycle_reaction(self):
        model = _make_atp_toy_model(with_egc=True)
        egc = detect_egcs(model)

        assert egc["egc_detected"] is True
        assert egc["detected_count"] == 1
        cycle = egc["detected_cycles"][0]
        assert cycle["carrier"] == "ATP"
        assert cycle["dissipation_flux"] == pytest.approx(1000.0)
        assert "R_SPURIOUS_ATP" in cycle["cycle_reactions_sample"]

    def test_textbook_model_is_egc_free_and_detects_injected_egc(self):
        model = load_model("textbook")
        clean_res = detect_egcs(model)
        assert clean_res["egc_detected"] is False
        assert "ATPM" in clean_res["relaxed_maintenance_bounds"]

        # Inject a spurious ATP-generating reaction inside a rollback context
        with model:
            bad = cobra.Reaction("R_BAD_ATP", lower_bound=0.0, upper_bound=1000.0)
            bad.add_metabolites(
                {
                    model.metabolites.get_by_id("adp_c"): -1.0,
                    model.metabolites.get_by_id("pi_c"): -1.0,
                    model.metabolites.get_by_id("h_c"): -1.0,
                    model.metabolites.get_by_id("atp_c"): 1.0,
                    model.metabolites.get_by_id("h2o_c"): 1.0,
                }
            )
            model.add_reactions([bad])
            dirty_res = detect_egcs(model)
            assert dirty_res["egc_detected"] is True
            assert any(c["carrier"] == "ATP" for c in dirty_res["detected_cycles"])


class TestRunModelQCAndComparison:
    def test_clean_model_passes_qc(self):
        model = _make_atp_toy_model(with_egc=False, atpm_lb=1.0)
        report = run_model_qc(model)

        assert report["overall_status"] == "pass"
        assert report["issue_count"] == 0
        assert report["metrics"]["growth_and_atpm"]["objective_value"] == pytest.approx(1.9)

    def test_issue_priority_ordering_and_zero_atpm_flag(self):
        model = _make_atp_toy_model(with_egc=True, atpm_lb=0.0)
        # Strip annotations to trigger P3 issue as well
        for met in model.metabolites:
            met.annotation = {}

        report = run_model_qc(model)
        priorities = [issue["priority"] for issue in report["issues"]]
        issue_ids = [issue["id"] for issue in report["issues"]]

        assert report["overall_status"] == "fail"
        assert priorities[0] == "P1_EGC"
        assert "ATPM_ZERO_LOWER_BOUND" in issue_ids
        assert "ANNOTATION_LOW_METABOLITES" in issue_ids
        assert priorities == sorted(priorities)

    def test_non_growth_model_skips_growth_failure(self):
        model = _make_atp_toy_model(with_egc=False, atpm_lb=0.0)
        model.reactions.get_by_id("EX_glc_c").lower_bound = 0.0

        report = run_model_qc(model, check_growth=False)
        issue_ids = [issue["id"] for issue in report["issues"]]
        assert "GROWTH_ZERO" not in issue_ids
        assert report["metrics"]["growth_and_atpm"]["growth_assessment"] == (
            "skipped_non_growth_model"
        )

    def test_compare_qc_reports_accepts_clean_fix_and_rejects_broken_fix(self):
        dirty = _make_atp_toy_model(with_egc=True, atpm_lb=1.0)
        before_report = run_model_qc(dirty, max_plausible_growth=200.0)
        assert before_report["metrics"]["egc"]["egc_detected"] is True

        # Good fix: block spurious reaction while preserving baseline growth
        fixed = _make_atp_toy_model(with_egc=False, atpm_lb=1.0)
        after_good = run_model_qc(fixed)
        # Compare against a baseline whose WT growth is finite/non-EGC-inflated
        clean_baseline = run_model_qc(fixed)
        clean_baseline["metrics"]["egc"]["egc_detected"] = True
        clean_baseline["issues"].append({"id": "EGC_ATP", "priority": "P1_EGC"})

        good_delta = compare_qc_reports(clean_baseline, after_good, min_growth_ratio=0.5)
        assert good_delta["verdict"] == "accepted"
        assert good_delta["egc_resolved"] is True
        assert good_delta["growth_preserved"] is True
        assert "EGC_ATP" in good_delta["resolved_issues"]

        # Bad fix: kill growth completely to remove EGC
        broken = _make_atp_toy_model(with_egc=False, atpm_lb=1.0)
        broken.reactions.get_by_id("GLYCOLYSIS").upper_bound = 0.0
        after_bad = run_model_qc(broken)
        bad_delta = compare_qc_reports(clean_baseline, after_bad, min_growth_ratio=0.5)
        assert bad_delta["verdict"] == "rejected"
        assert bad_delta["growth_preserved"] is False


class TestMemoteReportParser:
    def test_parse_memote_report_prioritizes_and_truncates(self):
        mock_report = {
            "tests": {
                "test_metabolite_annotation": {
                    "title": "Metabolite Annotation",
                    "summary": "Missing annotations.",
                    "result": "Warning",
                    "metric": 0.4,
                    "data": ["m1", "m2", "m3", "m4", "m5", "m6"],
                },
                "test_stoichiometric_consistency": {
                    "title": "Stoichiometric Consistency",
                    "summary": "Unbalanced reactions detected.",
                    "result": "Failed",
                    "metric": 0.0,
                    "data": {"rxn1": 1, "rxn2": 2},
                },
                "test_passing_check": {
                    "title": "Passed Check",
                    "summary": "All good.",
                    "result": "Passed",
                    "metric": 1.0,
                    "data": [],
                },
            }
        }

        parsed = parse_memote_report(mock_report, max_items=3)
        assert parsed["overall_status"] == "fail"
        assert parsed["issue_count"] == 2
        # P1 comes before P3
        assert parsed["issues"][0]["priority"] == "P1_EGC"
        assert parsed["issues"][1]["priority"] == "P3_ANNOTATION"
        assert len(parsed["issues"][1]["affected_ids"]) == 3
        assert parsed["issues"][1]["total_affected"] == 6
        assert "context_note" in parsed["issues"][1]

    def test_parse_existing_sample_memote_report_file(self):
        parsed = parse_memote_report_file("tests/sample_memote_report.json")
        assert "error" not in parsed
        assert parsed["source"] == "memote_json"
        assert isinstance(parsed["issues"], list)

    def test_parse_memote_report_handles_lowercase_and_per_entity_dicts(self):
        sample = {
            "tests": {
                "test_egc": {
                    "result": "failed",
                    "metric": 1,
                    "summary": "EGC found",
                },
                "test_met_formula": {
                    "result": {
                        "MNXM3": "failed",
                        "MNXM6": "passed",
                        "MNXM7": "warning",
                        "MNXM8": "skipped",
                    },
                    "metric": {
                        "MNXM3": 0.0,
                        "MNXM6": 1.0,
                        "MNXM7": 0.5,
                        "MNXM8": 1.0,
                    },
                    "summary": "Missing formula",
                },
                "test_all_passed_dict": {
                    "result": {"MNXM1": "passed", "MNXM2": "skipped"},
                    "summary": "Should be ignored",
                },
            }
        }
        parsed = parse_memote_report(sample, max_items=5)
        assert parsed["overall_status"] == "fail"
        assert parsed["issue_count"] == 2

        by_id = {i["id"]: i for i in parsed["issues"]}
        assert by_id["test_egc"]["priority"] == "P1_EGC"
        assert by_id["test_met_formula"]["affected_ids"] == ["MNXM3", "MNXM7"]
        assert by_id["test_met_formula"]["total_affected"] == 2
        assert by_id["test_met_formula"]["metric"] == {"MNXM3": 0.0, "MNXM7": 0.5}
        assert "MNXM6" not in by_id["test_met_formula"]["affected_ids"]
        assert "test_all_passed_dict" not in by_id

    def test_parse_memote_report_surfaces_bounded_per_entity_data(self):
        sample = {
            "tests": {
                "test_detect_energy_generating_cycles": {
                    "title": "Erroneous Energy-generating Cycles",
                    "summary": "This model makes ATP for free.",
                    "result": {"MNXM3": "failed", "MNXM6": "passed"},
                    "metric": {"MNXM3": 0.4, "MNXM6": 0.0},
                    "data": {
                        "MNXM3": ["ATPM", "free_atp", "R1", "R2", "R3"],
                        "MNXM6": ["IGNORED_RXN"],
                    },
                }
            }
        }
        parsed = parse_memote_report(sample, max_items=3)
        assert parsed["overall_status"] == "fail"
        issue = parsed["issues"][0]
        assert issue["priority"] == "P1_EGC"
        assert issue["affected_ids"] == ["MNXM3"]
        assert issue["metric"] == {"MNXM3": 0.4}
        assert issue["affected_details"] == {
            "MNXM3": ["ATPM", "free_atp", "R1", "...(+2 more)"]
        }
