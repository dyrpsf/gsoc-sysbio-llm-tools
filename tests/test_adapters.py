"""Tests for sysbio_drylab.adapters and standalone memote_parser."""

from __future__ import annotations

import pytest

from sysbio_drylab.adapters import CobrapyToolHandler
from sysbio_drylab.memote_parser import parse_memote_report


class TestCobrapyToolHandler:
    def test_unloaded_model_returns_clean_error(self):
        handler = CobrapyToolHandler()
        res = handler.optimize_model("missing_model")
        assert res["success"] is False
        assert "not loaded" in res["error"]

    def test_load_optimize_qc_and_delete_lifecycle(self):
        handler = CobrapyToolHandler()

        loaded = handler.load_model("textbook")
        assert loaded["success"] is True
        assert handler.cached_model_count() == 1
        assert handler.list_cached_models()["cached_models"] == 1

        stats = handler.get_model_stats("textbook")
        assert stats["success"] is True
        assert stats["statistics"]["reactions"] > 0

        opt = handler.optimize_model("textbook")
        assert opt["success"] is True
        assert opt["status"] == "optimal"
        assert opt["objective_value"] == pytest.approx(0.873922, rel=1e-3)

        rxn = handler.get_reaction_info("textbook", "PFK")
        assert rxn["success"] is True
        assert rxn["id"] == "PFK"

        fva = handler.run_fva("textbook", reaction_ids=["PFK"])
        assert fva["success"] is True
        assert "PFK" in fva["results"]

        egc = handler.detect_egcs("textbook")
        assert egc["success"] is True
        assert egc["egc_detected"] is False

        qc = handler.run_model_qc("textbook")
        assert qc["success"] is True
        assert qc["metrics"]["egc"]["egc_detected"] is False

        delta = handler.compare_qc(qc, qc)
        assert delta["success"] is True
        assert delta["verdict"] == "accepted"

        deleted = handler.delete_cached_model("textbook")
        assert deleted["success"] is True
        assert handler.cached_model_count() == 0

        delete_again = handler.delete_cached_model("textbook")
        assert delete_again["success"] is False

    def test_gene_knockout_through_handler(self):
        handler = CobrapyToolHandler()
        handler.load_model("textbook")

        ko = handler.gene_knockout("textbook", "b0008")
        assert ko["success"] is True
        assert ko["wildtype_status"] == "optimal"
        assert ko["knockout_status"] == "optimal"
        assert isinstance(ko["essential"], bool)


def test_memote_parser_works_standalone():
    parsed = parse_memote_report(
        {
            "tests": {
                "test_atp_production": {
                    "title": "ATP Production",
                    "summary": "Failed ATP check.",
                    "result": "Failed",
                    "metric": 0.0,
                    "data": ["ATPM"],
                }
            }
        }
    )
    assert parsed["overall_status"] == "fail"
    assert parsed["issues"][0]["priority"] == "P2_GROWTH_ATPM"
