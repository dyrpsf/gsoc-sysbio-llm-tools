# MEMOTE Context Filter Skills

## Purpose
Convert verbose MEMOTE JSON reports into compact, prioritized, LLM-safe QC feedback via the `memote-mcp` FastMCP server without exhausting the context window.

## Available MCP Tool
* `filter_memote_report(raw_report, max_items=5)` — Filters a raw MEMOTE JSON dictionary to only failing, warning, or error tests, caps affected ID lists to `max_items`, and sorts issues by biological severity.
* *(Legacy HTTP fallback on port `5002`: `POST /mcp/memote/filter?max_items=5`.)*

## Output Schema & Priority Order
Returns `{source, overall_status, issue_count, issues}` where each issue is sorted into:
1. **`P1_EGC`** — Energy-generating cycles, stoichiometric consistency, mass/charge balance.
2. **`P2_GROWTH_ATPM`** — Biomass production, growth feasibility, ATP maintenance.
3. **`P3_ANNOTATION`** — MIRIAM, SBO, and database identifier coverage.
4. **`P4_GENERAL`** — All remaining failed or warning checks.

## Usage Rules
1. **Never paste raw MEMOTE JSON into reasoning context.** Always pass it through `filter_memote_report` first.
2. Work top-down from `P1_EGC` before addressing lower-priority annotation gaps.
3. If `overall_status == "pass"`, conclude immediately without extra re-checks.
4. When an issue includes `context_note` (truncated list or summarized dictionary), inspect only the specific IDs in `affected_ids` using `cobrapy-mcp` (`get_reaction_info`) or read-only Neo4j neighborhood queries—do not expand the full raw array.