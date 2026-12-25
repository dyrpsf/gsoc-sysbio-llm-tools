"""Pure-stdlib MEMOTE JSON report parser with prioritized, context-safe output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PRIORITY_RANK = {
    "P1_EGC": 1,
    "P2_GROWTH_ATPM": 2,
    "P3_ANNOTATION": 3,
    "P4_GENERAL": 4,
}


def truncate_ids(items: list[str], max_items: int) -> tuple[list[str], int]:
    """Return a context-safe slice of IDs along with the original count."""
    total = len(items)
    if total <= max_items:
        return list(items), total
    return list(items[:max_items]), total


def _classify_memote_priority(test_id: str, title: str) -> tuple[str, str]:
    """Map a MEMOTE test ID/title to Dräger's priority hierarchy."""
    haystack = f"{test_id} {title}".lower()
    if any(k in haystack for k in ("energy", "cycle", "stoichiometric", "charge", "mass")):
        return "P1_EGC", "high"
    if any(k in haystack for k in ("growth", "biomass", "atp", "production", "feasible")):
        return "P2_GROWTH_ATPM", "high"
    if any(k in haystack for k in ("annotation", "miriam", "sbo", "identifier", "uniprot")):
        return "P3_ANNOTATION", "low"
    return "P4_GENERAL", "medium"


def parse_memote_report(report_data: dict[str, Any], max_items: int = 5) -> dict[str, Any]:
    """Convert a raw MEMOTE JSON dict into the unified, context-safe QC schema."""
    issues: list[dict[str, Any]] = []
    tests = report_data.get("tests", {})

    for test_id, test_info in tests.items():
        if not isinstance(test_info, dict):
            continue
        raw_result = str(test_info.get("result", "")).strip().lower()
        if raw_result not in {"failed", "warning", "error"}:
            continue

        title = str(test_info.get("title", test_id))
        priority, default_severity = _classify_memote_priority(test_id, title)
        severity = "medium" if raw_result == "warning" else default_severity

        raw_data = test_info.get("data", [])
        if isinstance(raw_data, list):
            affected_sample, total_affected = truncate_ids(
                [str(item) for item in raw_data], max_items
            )
            truncation_note = (
                f"...and {total_affected - max_items} more items omitted to protect context."
                if total_affected > max_items
                else None
            )
        elif isinstance(raw_data, dict):
            keys = [str(k) for k in raw_data.keys()]
            affected_sample, total_affected = truncate_ids(keys, max_items)
            truncation_note = (
                f"Dictionary with {total_affected} entries summarized by top-level keys."
            )
        else:
            affected_sample = []
            total_affected = 0
            truncation_note = None

        issue_entry: dict[str, Any] = {
            "id": str(test_id),
            "priority": priority,
            "severity": severity,
            "result": test_info.get("result"),
            "title": title,
            "details": str(test_info.get("summary", "No description provided.")),
            "metric": test_info.get("metric"),
            "affected_ids": affected_sample,
            "total_affected": total_affected,
        }
        if truncation_note:
            issue_entry["context_note"] = truncation_note
        issues.append(issue_entry)

    issues.sort(key=lambda item: PRIORITY_RANK.get(item["priority"], 99))
    overall_status = (
        "pass"
        if not issues
        else (
            "fail" if any(i["severity"] in {"critical", "high"} for i in issues) else "warning"
        )
    )

    return {
        "source": "memote_json",
        "overall_status": overall_status,
        "issue_count": len(issues),
        "issues": issues,
    }


def parse_memote_report_file(file_path: str | Path, max_items: int = 5) -> dict[str, Any]:
    """Load and parse a MEMOTE JSON file into the unified QC schema."""
    path = Path(file_path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            report_data = json.load(handle)
        return parse_memote_report(report_data, max_items=max_items)
    except FileNotFoundError:
        return {"error": f"Report not found at {path}."}
    except json.JSONDecodeError:
        return {"error": "Invalid JSON format in the MEMOTE report."}
    except Exception as exc:
        return {"error": f"Unexpected pipeline error: {exc}"}
