# COBRApy & Dry Lab QC Skills

## Purpose
Run deterministic Flux Balance Analysis (FBA), Flux Variability Analysis (FVA), gene knockouts, and prioritized Quality Control (QC) on Genome-scale Metabolic Models (GEMs) via the `cobrapy-mcp` FastMCP server.

## Available MCP Tools
1. `load_model_endpoint(model_id, model_path=None)` — Load an SBML file or built-in COBRApy model into cache. Must be called first.
2. `get_model_stats(model_id)` — Return reaction, metabolite, gene, compartment counts, and objective expression.
3. `optimize_model(model_id, flux_sample_size=10)` — Run FBA; returns `status`, `is_optimal`, `objective_value`, and sampled fluxes.
4. `get_reaction_info(model_id, reaction_id)` — Return stoichiometry, bounds, subsystem, and Boolean `gene_reaction_rule` (GPR).
5. `run_fva(model_id, reaction_ids=None, fraction_of_optimum=1.0)` — Compute min/max fluxes (defaults to first 10 reactions if omitted).
6. `gene_knockout(model_id, gene_id, essentiality_threshold=0.01, check_growth=True)` — Simulate a single-gene knockout inside a rollback context.
7. `detect_model_egcs(model_id, max_cycle_reactions=10)` — Test closed-uptake energy dissipation (`ATP`, `NADH`, `NADPH`, `PROTON`) and identify minimal active cycle reactions via pFBA.
8. `run_model_qc(model_id, check_growth=True, min_annotation_coverage=0.8, max_items=5)` — Run full prioritized QC and emit structured remediation feedback.

## Recommended Workflow
1. Call `load_model_endpoint` once per model ID.
2. Run `run_model_qc` (or `detect_model_egcs` for targeted EGC checks) before proposing edits.
3. Address reported issues strictly by priority: **`P1_EGC`** → **`P2_GROWTH_ATPM`** → **`P3_ANNOTATION`**.
4. If `overall_status == "pass"`, stop—do not run redundant verification loops.

## Interpreting Results & Limitations
* **`0.0` vs. `None`:** `status == "optimal"` with `objective_value == 0.0` is a valid zero-growth outcome (e.g., lethal knockout or blocked uptake). `objective_value == None` means the solve was non-optimal (`infeasible`, `unbounded`, `time_limit`) or non-finite (`NaN`/`inf`); never treat `None` as zero growth.
* **Non-growth models:** For human tissue or non-growth-optimizing models, pass `check_growth=False` to `gene_knockout` and `run_model_qc`.
* **ATPM integrity:** `detect_model_egcs` temporarily relaxes positive `ATPM`/`NGAM` lower bounds inside a rollback context; `run_model_qc` flags `ATPM_ZERO_LOWER_BOUND` if maintenance was inadvertently zeroed out.
* **Non-destructive execution:** `gene_knockout` and `detect_model_egcs` restore the cached model automatically after execution.
* **Boolean GPR authority:** Always evaluate gene knockouts here, never from Neo4j graph edges.