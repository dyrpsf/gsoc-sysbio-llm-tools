"""Offline tests for sysbio_drylab.llm_proposer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from sysbio_drylab.benchmark import build_default_benchmark_suite, grade_task_submission
from sysbio_drylab.harness import ClosedLoopDryLabHarness, WorldModelState
from sysbio_drylab.llm_proposer import (
    LLMConfig,
    LLMRepairProposer,
    build_repair_prompt,
    format_benchmark_markdown,
    main,
    parse_llm_edits_response,
    resolve_llm_config,
)
from sysbio_drylab.qc_feedback import run_model_qc


class TestResponseParser:
    def test_parses_markdown_fenced_json_with_commentary(self):
        raw = (
            "Here is the targeted fix for the transhydrogenase EGC:\n"
            "```json\n"
            '{"reasoning": "Restrict THD2 reverse flux", '
            '"edits": [{"reaction_id": "THD2", "lower_bound": 0.0}]}\n'
            "```\n"
        )
        parsed = parse_llm_edits_response(raw)
        assert parsed["ok"] is True
        assert parsed["reasoning"] == "Restrict THD2 reverse flux"
        assert parsed["edits"] == [{"reaction_id": "THD2", "lower_bound": 0.0}]
        assert parsed["skipped_malformed"] == 0

    def test_filters_malformed_bounds_and_invalid_entries(self):
        raw = json.dumps(
            {
                "reasoning": "Mixed valid and invalid",
                "edits": [
                    {"reaction_id": "THD2", "lower_bound": 0.0},
                    {"reaction_id": "BAD_BOOL", "lower_bound": True},
                    {"reaction_id": "NO_BOUNDS"},
                    {"reaction_id": "", "lower_bound": 0.0},
                    "not-a-dict",
                ],
            }
        )
        parsed = parse_llm_edits_response(raw)
        assert parsed["ok"] is True
        assert parsed["edits"] == [{"reaction_id": "THD2", "lower_bound": 0.0}]
        assert parsed["skipped_malformed"] == 4

    def test_handles_non_json_output_gracefully(self):
        parsed = parse_llm_edits_response("I am not sure what to edit.")
        assert parsed["ok"] is False
        assert parsed["edits"] == []


class TestLLMConfigAndPrompt:
    def test_resolve_config_prefers_gemini_when_only_gemini_key_set(self, monkeypatch):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        cfg = resolve_llm_config()
        assert cfg.api_key == "test-gemini-key"
        assert "generativelanguage.googleapis.com" in cfg.base_url
        assert cfg.model == "gemini-3.5-flash-lite"
        assert cfg.temperature is None
        assert cfg.reasoning_effort is None

    def test_prompt_includes_rejected_attempts_and_compact_context(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_03_proton_pump_egc_remediation"]
        qc = run_model_qc(task.model)

        world = WorldModelState(
            model_id=task.model.id,
            check_growth=True,
            baseline_qc=qc,
            current_qc=qc,
            compact_context="THD2: ... [-1000, 1000]",
            rejected_attempts=[
                {
                    "iteration": 1,
                    "edits": [{"reaction_id": "ATPS4r", "upper_bound": 0.0}],
                    "reason": "growth_preserved=False",
                }
            ],
        )
        sys_p, usr_p = build_repair_prompt(task.model, world)
        assert "P1_EGC" in sys_p
        assert "ATPS4r" in usr_p
        assert "growth_preserved=False" in usr_p
        assert "THD2: ... [-1000, 1000]" in usr_p


class TestLLMProposerIntegration:
    def test_mock_http_transport_retries_after_rejection_and_tracks_tokens(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_03_proton_pump_egc_remediation"]

        responses = [
            # Attempt 1: lazy ATPS4r knockout -> rejected by Critic
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "reasoning": "Block ATP synthase",
                                    "edits": [
                                        {
                                            "reaction_id": "ATPS4r",
                                            "lower_bound": 0.0,
                                            "upper_bound": 0.0,
                                        }
                                    ],
                                }
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 40,
                    "total_tokens": 340,
                },
            },
            # Attempt 2: sees rejection in prompt, proposes targeted THD2 fix
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "```json\n"
                                '{"reasoning": "Restrict reverse THD2", '
                                '"edits": [{"reaction_id": "THD2", "lower_bound": 0.0}]}\n'
                                "```"
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 360,
                    "completion_tokens": 35,
                    "total_tokens": 395,
                },
            },
        ]
        seen_bodies: list[dict] = []

        def mock_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            idx = len(seen_bodies) - 1
            return httpx.Response(200, json=responses[idx])

        client = httpx.Client(transport=httpx.MockTransport(mock_handler))
        config = LLMConfig(
            api_key="dummy-key",
            base_url="https://mock.llm.local/v1",
            model="mock-gemini",
            reasoning_effort="low",
        )
        proposer = LLMRepairProposer(config=config, http_client=client)
        harness = ClosedLoopDryLabHarness(proposer=proposer)

        result = harness.run(task.model, max_iterations=4)
        client.close()

        assert result["status"] == "remediated"
        assert result["iterations"] == 2
        assert len(result["rejected_attempts"]) == 1
        assert len(seen_bodies) == 2
        # Confirm temperature is omitted when None and reasoning_effort is forwarded
        assert "temperature" not in seen_bodies[0]
        assert seen_bodies[0]["reasoning_effort"] == "low"
        # Confirm second LLM call received the first rejection in its user prompt
        second_user_msg = seen_bodies[1]["messages"][1]["content"]
        assert "ATPS4r" in second_user_msg
        assert "growth_preserved=False" in second_user_msg

        telemetry = proposer.telemetry()
        assert telemetry["total_calls"] == 2
        assert telemetry["api_errors"] == 0
        assert telemetry["last_error"] is None
        assert telemetry["prompt_tokens"] == 660
        assert telemetry["completion_tokens"] == 75
        assert telemetry["total_tokens"] == 735
        assert telemetry["parse_failures"] == 0

        graded = grade_task_submission(
            task,
            {
                "egc_detected": result["egc_detected_initial"],
                "edits": result["accepted_edits"],
            },
        )
        assert graded["passed"] is True

    def test_http_status_error_is_tracked_separately_from_parse_failures(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_02_atp_egc_remediation"]

        def error_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, text='{"error": {"message": "Model not found"}}')

        client = httpx.Client(transport=httpx.MockTransport(error_handler))
        config = LLMConfig(
            api_key="dummy-key",
            base_url="https://mock.llm.local/v1",
            model="retired-model",
        )
        proposer = LLMRepairProposer(config=config, http_client=client)
        harness = ClosedLoopDryLabHarness(proposer=proposer)

        result = harness.run(task.model, max_iterations=2)
        client.close()

        assert result["status"] == "unresolved"
        assert proposer.api_errors == 1
        assert proposer.parse_failures == 0
        assert proposer.last_error is not None
        assert "HTTP 404" in proposer.last_error

    def test_markdown_scorecard_renders_tasks_and_telemetry(self):
        fake_report = {
            "total_qc_tasks": 1,
            "passed_qc_tasks": 1,
            "pass_rate": 1.0,
            "tasks": [
                {
                    "task_id": "case_02_atp_egc_remediation",
                    "status": "remediated",
                    "passed": True,
                    "iterations": 1,
                    "accepted_edits_count": 1,
                    "rejected_attempts_count": 0,
                    "elapsed_seconds": 0.42,
                }
            ],
        }
        md = format_benchmark_markdown(
            fake_report,
            telemetry={
                "model": "gemini-3.5-flash-lite",
                "total_calls": 1,
                "total_tokens": 500,
                "prompt_tokens": 450,
                "completion_tokens": 50,
                "api_errors": 0,
                "parse_failures": 0,
                "last_error": None,
            },
        )
        assert "| `case_02_atp_egc_remediation` |" in md
        assert "**Pass Rate:** 1/1 (100.0%)" in md
        assert "gemini-3.5-flash-lite" in md
        assert "0 API error(s)" in md

    def test_missing_api_key_records_error_without_crashing_harness(self):
        tasks = {t.task_id: t for t in build_default_benchmark_suite()}
        task = tasks["case_02_atp_egc_remediation"]

        proposer = LLMRepairProposer(
            config=LLMConfig(
                api_key="",
                base_url="https://example.invalid/v1",
                model="x",
            )
        )
        harness = ClosedLoopDryLabHarness(proposer=proposer)
        result = harness.run(task.model, max_iterations=2)

        assert result["status"] == "unresolved"
        assert proposer.api_errors == 1
        assert proposer.parse_failures == 0
        assert proposer.last_error is not None
        assert pytest.approx(proposer.total_tokens) == 0

    def test_cli_heuristic_mode_exports_ecoli_core_artifacts(self, tmp_path: Path):
        main(["--heuristic", "--export-dir", str(tmp_path)])
        json_file = tmp_path / "ecoli_core_heuristic_report.json"
        md_file = tmp_path / "ecoli_core_heuristic_scorecard.md"
        assert json_file.exists()
        assert md_file.exists()

        payload = json.loads(json_file.read_text(encoding="utf-8"))
        assert payload["report"]["passed_qc_tasks"] == 5
        assert payload["report"]["pass_rate"] == 1.0
        assert "**Pass Rate:** 5/5 (100.0%)" in md_file.read_text(encoding="utf-8")
