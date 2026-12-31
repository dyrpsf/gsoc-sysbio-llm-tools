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

FAILING_RESULTS = {"failed", "warning", "error"}


def truncate_ids(items: list[str], max_items: int) -> tuple[list[str], int]:
    """Return a context-safe slice of IDs along with the original count."""
    total = len(items)
    if total <= max_items:
        return list(items), total
    return list(items[:max_items]), total


def _classify_memote_priority(test_id: str, title: str) -> tuple[str, str]:
    """Map a MEMOTE test ID/title to Dräger's priority hierarchy."""
    haystack = f"{test_id} {title}".lower()
    if any(
        k in haystack for k in ("energy", "egc", "cycle", "stoichiometric", "charge", "mass")
    ):
        return "P1_EGC", "high"
    if any(k in haystack for k in ("growth", "biomass", "atp", "production", "feasible")):
        return "P2_GROWTH_ATPM", "high"
    if any(k in haystack for k in ("annotation", "miriam", "sbo", "identifier", "uniprot")):
        return "P3_ANNOTATION", "low"
    return "P4_GENERAL", "medium"


def _evaluate_test_result(
    raw_result_obj: Any,
) -> tuple[str | None, Any, list[str] | None, int]:
    """Normalize scalar or per-entity dict MEMOTE results.

    Returns (normalized_status, reported_result_value, failing_ids_or_none, dict_size).
    """
    if isinstance(raw_result_obj, dict):
        failing_ids: list[str] = []
        statuses: set[str] = set()
        for entity_id, status in raw_result_obj.items():
            norm = str(status).strip().lower()
            if norm in FAILING_RESULTS:
                failing_ids.append(str(entity_id))
                statuses.add(norm)
        if not failing_ids:
            return None, None, None, len(raw_result_obj)
        if "error" in statuses:
            effective = "error"
        elif "failed" in statuses:
            effective = "failed"
        else:
            effective = "warning"
        return effective, effective, failing_ids, len(raw_result_obj)

    norm_scalar = str(raw_result_obj if raw_result_obj is not None else "").strip().lower()
    if norm_scalar not in FAILING_RESULTS:
        return None, None, None, 0
    return norm_scalar, raw_result_obj, None, 0


def _summarize_entity_data(
    raw_data: Any, affected_sample: list[str], max_items: int
) -> dict[str, Any]:
    """Extract context-bounded per-entity data (e.g., EGC cycle reactions)."""
    if not isinstance(raw_data, dict):
        return {}
    details: dict[str, Any] = {}
    for entity_id in affected_sample:
        if entity_id not in raw_data:
            continue
        val = raw_data[entity_id]
        if isinstance(val, list):
            if not val:
                continue
            sample, total = truncate_ids([str(x) for x in val], max_items)
            if total > max_items:
                sample.append(f"...(+{total - max_items} more)")
            details[entity_id] = sample
        elif isinstance(val, dict):
            if not val:
                continue
            sample, total = truncate_ids([str(k) for k in val.keys()], max_items)
            if total > max_items:
                sample.append(f"...(+{total - max_items} more)")
            details[entity_id] = sample
        elif val not in (None, ""):
            details[entity_id] = val
    return details


def parse_memote_report(report_data: dict[str, Any], max_items: int = 5) -> dict[str, Any]:
    """Convert a raw MEMOTE JSON dict into the unified, context-safe QC schema."""
    issues: list[dict[str, Any]] = []
    tests = report_data.get("tests", {})

    for test_id, test_info in tests.items():
        if not isinstance(test_info, dict):
            continue

        norm_status, reported_result, failing_ids, result_dict_size = _evaluate_test_result(
            test_info.get("result")
        )
        if norm_status is None:
            continue

        title = str(test_info.get("title", test_id))
        priority, default_severity = _classify_memote_priority(test_id, title)
        severity = "medium" if norm_status == "warning" else default_severity

        affected_details: dict[str, Any] = {}
        if failing_ids is not None:
            affected_sample, total_affected = truncate_ids(failing_ids, max_items)
            affected_details = _summarize_entity_data(
                test_info.get("data"), affected_sample, max_items
            )
            truncation_note = (
                f"Per-entity result: {total_affected}/{result_dict_size} entries "
                "failed/warned (passing entries omitted)."
            )
            if total_affected > max_items:
                truncation_note += (
                    f" ...and {total_affected - max_items} more failing IDs omitted "
                    "to protect context."
                )
        else:
            raw_data = test_info.get("data", [])
            if isinstance(raw_data, list):
                affected_sample, total_affected = truncate_ids(
                    [str(item) for item in raw_data], max_items
                )
                truncation_note = (
                    f"...and {total_affected - max_items} more items omitted "
                    "to protect context."
                    if total_affected > max_items
                    else None
                )
            elif isinstance(raw_data, dict):
                keys = [str(k) for k in raw_data.keys()]
                affected_sample, total_affected = truncate_ids(keys, max_items)
                truncation_note = (
                    f"Dictionary with {total_affected} entries summarized by "
                    "top-level keys."
                )
            else:
                affected_sample = []
                total_affected = 0
                truncation_note = None

        raw_metric = test_info.get("metric")
        if failing_ids is not None and isinstance(raw_metric, dict):
            metric_value: Any = {k: raw_metric[k] for k in affected_sample if k in raw_metric}
        else:
            metric_value = raw_metric

        issue_entry: dict[str, Any] = {
            "id": str(test_id),
            "priority": priority,
            "severity": severity,
            "result": reported_result,
            "title": title,
            "details": str(test_info.get("summary", "No description provided.")),
            "metric": metric_value,
            "affected_ids": affected_sample,
            "total_affected": total_affected,
        }
        if truncation_note:
            issue_entry["context_note"] = truncation_note
        if affected_details:
            issue_entry["affected_details"] = affected_details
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
