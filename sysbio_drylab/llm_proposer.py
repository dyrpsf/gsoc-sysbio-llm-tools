"""Provider-agnostic LLM proposer for the closed-loop Dry Lab harness.

Supports any OpenAI-compatible Chat Completions endpoint (Gemini OpenAI-compat,
OpenAI, OpenRouter, or local Ollama/vLLM) using httpx, with resilient JSON edit
extraction, World Model retry feedback, and exact token/call telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cobra
import httpx

from sysbio_drylab.benchmark import build_default_benchmark_suite
from sysbio_drylab.harness import (
    ACTIONABLE_PRIORITIES,
    ClosedLoopDryLabHarness,
    WorldModelState,
)

CompletionFn = Callable[[str, str], tuple[str, dict[str, int]]]

SYSTEM_PROMPT = """You are a mechanistic metabolic modeling repair agent.
Your task is to propose minimal, biologically sound reaction-bound edits that resolve
highest-priority QC defects in a COBRApy model without breaking valid growth.

Rules:
1. Resolve issues strictly in priority order: P1_EGC first, then P2_GROWTH_ATPM.
2. Only reference reaction IDs explicitly shown in the provided model context.
3. Never destroy core energy/growth reactions (such as ATPS4r or biomass) to mask an EGC.
4. For reversible-cycle EGCs, prefer restricting the spurious reverse direction (e.g.
   lower_bound: 0.0) over deleting essential forward flux.
5. Never repeat a previously rejected edit.
6. Return ONLY a single JSON object matching this exact schema:
{
  "reasoning": "brief scientific justification",
  "edits": [
    {"reaction_id": "RXN_ID", "lower_bound": 0.0, "upper_bound": 1000.0}
  ]
}
Omit lower_bound or upper_bound if you only want to change one bound.
If no further edits are needed, return {"reasoning": "...", "edits": []}."""


@dataclass(frozen=True)
class LLMConfig:
    """Connection configuration for an OpenAI-compatible LLM endpoint."""

    api_key: str
    base_url: str
    model: str
    temperature: float | None = None
    reasoning_effort: str | None = None
    timeout_seconds: float = 90.0


def resolve_llm_config(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    timeout_seconds: float = 90.0,
) -> LLMConfig:
    """Resolve endpoint credentials from explicit args or environment variables."""
    env_llm_key = os.getenv("LLM_API_KEY", "").strip()
    env_gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    env_openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    resolved_key = (api_key or env_llm_key or env_gemini_key or env_openai_key).strip()
    using_gemini = bool(env_gemini_key and not env_llm_key and not env_openai_key)

    default_url = (
        "https://generativelanguage.googleapis.com/v1beta/openai"
        if using_gemini
        else "https://api.openai.com/v1"
    )
    default_model = "gemini-3.5-flash-lite" if using_gemini else "gpt-4o-mini"

    resolved_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
    resolved_model = (model or os.getenv("LLM_MODEL") or default_model).strip()

    return LLMConfig(
        api_key=resolved_key,
        base_url=resolved_url,
        model=resolved_model,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds,
    )


def build_repair_prompt(
    model: cobra.Model,
    world_state: WorldModelState,
) -> tuple[str, str]:
    """Construct compact (system_prompt, user_prompt) from current WorldModelState."""
    actionable_issues = [
        issue
        for issue in world_state.current_qc.get("issues", [])
        if issue.get("priority") in ACTIONABLE_PRIORITIES
    ]
    growth_metrics = world_state.current_qc.get("metrics", {}).get("growth_and_atpm", {})

    payload: dict[str, Any] = {
        "model_id": model.id,
        "check_growth": world_state.check_growth,
        "current_growth": {
            "status": growth_metrics.get("status"),
            "objective_value": growth_metrics.get("objective_value"),
            "assessment": growth_metrics.get("growth_assessment"),
            "maintenance_reactions": growth_metrics.get("maintenance_reactions", []),
        },
        "actionable_issues": actionable_issues,
        "accepted_edits_so_far": world_state.accepted_edits,
        "rejected_attempts": world_state.rejected_attempts,
    }

    user_sections = [
        "Current QC State (JSON):",
        json.dumps(payload, indent=2),
        "",
        "Affected Reactions (Compact Format):",
        world_state.compact_context or f"# Model: {model.id} (no focus reactions)",
        "",
        "Propose the next minimal edit batch as valid JSON only.",
    ]
    return SYSTEM_PROMPT, "\n".join(user_sections)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw or markdown-fenced LLM output."""
    text = raw_text.strip()
    if not text:
        return None

    # Fast path: valid JSON directly
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: scan for JSON object starting at each '{'
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _coerce_finite_bound(value: Any) -> tuple[bool, float | None]:
    """Validate an optional reaction bound; returns (is_valid, float_or_none)."""
    if value is None:
        return True, None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False, None
    fval = float(value)
    if not math.isfinite(fval):
        return False, None
    return True, fval


def parse_llm_edits_response(raw_text: str) -> dict[str, Any]:
    """Parse and validate LLM JSON output into normalized reaction edits."""
    parsed = _extract_json_object(raw_text)
    if parsed is None:
        return {
            "ok": False,
            "reasoning": "",
            "edits": [],
            "error": "No valid JSON object found in LLM response.",
        }

    raw_edits = parsed.get("edits")
    if not isinstance(raw_edits, list):
        return {
            "ok": False,
            "reasoning": str(parsed.get("reasoning", "")),
            "edits": [],
            "error": "JSON object missing a list 'edits' field.",
        }

    valid_edits: list[dict[str, Any]] = []
    skipped = 0
    for item in raw_edits:
        if not isinstance(item, dict):
            skipped += 1
            continue

        rxn_id = item.get("reaction_id")
        if not isinstance(rxn_id, str) or not rxn_id.strip():
            skipped += 1
            continue

        lb_ok, lb_val = _coerce_finite_bound(item.get("lower_bound"))
        ub_ok, ub_val = _coerce_finite_bound(item.get("upper_bound"))
        if not (lb_ok and ub_ok) or (lb_val is None and ub_val is None):
            skipped += 1
            continue

        normalized: dict[str, Any] = {"reaction_id": rxn_id.strip()}
        if lb_val is not None:
            normalized["lower_bound"] = lb_val
        if ub_val is not None:
            normalized["upper_bound"] = ub_val
        valid_edits.append(normalized)

    return {
        "ok": True,
        "reasoning": str(parsed.get("reasoning", "")),
        "edits": valid_edits,
        "skipped_malformed": skipped,
    }


class LLMRepairProposer:
    """Callable proposer bridging ClosedLoopDryLabHarness to an LLM endpoint."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        completion_fn: CompletionFn | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config if config is not None else resolve_llm_config()
        self._completion_fn = completion_fn
        self._http_client = http_client

        self.total_calls = 0
        self.api_errors = 0
        self.parse_failures = 0
        self.last_error: str | None = None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.call_logs: list[dict[str, Any]] = []

    def _call_chat_completions(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, dict[str, int]]:
        """Invoke an OpenAI-compatible /chat/completions endpoint via httpx."""
        if not self.config.api_key:
            raise RuntimeError(
                "Missing LLM API key. Set LLM_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY."
            )

        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        if self.config.reasoning_effort is not None:
            body["reasoning_effort"] = self.config.reasoning_effort

        if self._http_client is not None:
            response = self._http_client.post(url, headers=headers, json=body)
        else:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                response = client.post(url, headers=headers, json=body)

        response.raise_for_status()
        data = response.json()

        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")

        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
            "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
            "total_tokens": int(usage_raw.get("total_tokens") or 0),
        }
        return content, usage

    def __call__(
        self,
        model: cobra.Model,
        world_state: WorldModelState,
    ) -> list[dict[str, Any]]:
        """Generate candidate reaction-bound edits for the current harness step."""
        system_prompt, user_prompt = build_repair_prompt(model, world_state)
        self.total_calls += 1

        try:
            if self._completion_fn is not None:
                raw_text, usage = self._completion_fn(system_prompt, user_prompt)
            else:
                raw_text, usage = self._call_chat_completions(system_prompt, user_prompt)
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300].strip()
            err_msg = f"HTTP {exc.response.status_code}: {detail}"
            self.api_errors += 1
            self.last_error = err_msg
            self.call_logs.append({"model_id": model.id, "ok": False, "error": err_msg})
            return []
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            self.api_errors += 1
            self.last_error = err_msg
            self.call_logs.append({"model_id": model.id, "ok": False, "error": err_msg})
            return []

        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))
        self.total_tokens += int(
            usage.get(
                "total_tokens",
                int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
            )
        )

        parsed = parse_llm_edits_response(raw_text)
        if not parsed["ok"]:
            self.parse_failures += 1

        self.call_logs.append(
            {
                "model_id": model.id,
                "ok": parsed["ok"],
                "reasoning": parsed.get("reasoning", ""),
                "edits": parsed.get("edits", []),
                "usage": usage,
            }
        )
        return list(parsed["edits"])

    def telemetry(self) -> dict[str, Any]:
        """Return aggregated call and token usage statistics."""
        return {
            "model": self.config.model,
            "base_url": self.config.base_url,
            "total_calls": self.total_calls,
            "api_errors": self.api_errors,
            "parse_failures": self.parse_failures,
            "last_error": self.last_error,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def format_benchmark_markdown(
    report: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
) -> str:
    """Format a harness benchmark report into a compact Markdown scorecard."""
    lines = [
        "### Dry Lab QC Benchmark Scorecard",
        "",
        "| Task | Status | Passed | Iterations | Accepted | Rejected | Time (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for task in report.get("tasks", []):
        passed_mark = "PASS" if task.get("passed") else "FAIL"
        lines.append(
            f"| `{task['task_id']}` | {task['status']} | {passed_mark} | "
            f"{task['iterations']} | {task['accepted_edits_count']} | "
            f"{task['rejected_attempts_count']} | {task['elapsed_seconds']} |"
        )

    lines.append("")
    lines.append(
        f"**Pass Rate:** {report['passed_qc_tasks']}/{report['total_qc_tasks']} "
        f"({report['pass_rate'] * 100:.1f}%)"
    )
    if telemetry is not None:
        lines.append(
            f"**LLM Telemetry ({telemetry['model']}):** "
            f"{telemetry['total_calls']} calls, "
            f"{telemetry['total_tokens']} total tokens "
            f"({telemetry['prompt_tokens']} prompt / "
            f"{telemetry['completion_tokens']} completion), "
            f"{telemetry.get('api_errors', 0)} API error(s), "
            f"{telemetry['parse_failures']} parse failure(s)."
        )
        if telemetry.get("last_error"):
            lines.append(f"**Last API Error:** `{telemetry['last_error']}`")
    return "\n".join(lines)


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


def _preview_dry_run() -> dict[str, Any]:
    """Build prompts for all QC benchmark tasks offline and estimate token sizes."""
    tasks = [t for t in build_default_benchmark_suite() if t.category == "qc_remediation"]
    previews: list[dict[str, Any]] = []

    for task in tasks:
        harness = ClosedLoopDryLabHarness(proposer=lambda _m, _w: [])
        baseline = harness.run(task.model, check_growth=task.check_growth, max_iterations=0)
        world = WorldModelState(
            model_id=task.model.id,
            check_growth=task.check_growth,
            baseline_qc=baseline["baseline_qc"],
            current_qc=baseline["baseline_qc"],
        )
        sys_p, usr_p = build_repair_prompt(task.model, world)
        previews.append(
            {
                "task_id": task.task_id,
                "actionable": world.has_actionable_issues(),
                "estimated_prompt_tokens": (len(sys_p) + len(usr_p)) // 4,
            }
        )
    return {"mode": "dry_run", "tasks": previews}


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for offline preview, heuristic run, or live LLM evaluation."""
    parser = argparse.ArgumentParser(
        description="Run or dry-run the repair harness on the e_coli_core QC benchmark suite."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute live LLM calls using LLM_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--heuristic",
        action="store_true",
        help="Run the offline HeuristicRepairProposer and render a scorecard.",
    )
    parser.add_argument("--model", default=None, help="Override LLM model name.")
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compat base URL.")
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["minimal", "low", "medium", "high"],
        help="Optional reasoning_effort for thinking models (e.g., low for gemini-3.8-flash).",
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
        default=5,
        help="Max closed-loop repair iterations per task.",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Optional directory to write JSON and Markdown evaluation artifacts.",
    )
    args = parser.parse_args(argv)

    if not args.live and not args.heuristic:
        print(json.dumps(_preview_dry_run(), indent=2))
        return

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
            max_iterations=args.max_iterations,
            measure_compression=True,
        )
        telemetry = proposer.telemetry()
        prefix = f"ecoli_core_live_{config.model.replace('/', '_')}"
    else:
        harness = ClosedLoopDryLabHarness()
        report = harness.run_on_benchmark_suite(
            max_iterations=args.max_iterations,
            measure_compression=True,
        )
        prefix = "ecoli_core_heuristic"

    print(format_benchmark_markdown(report, telemetry=telemetry))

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
