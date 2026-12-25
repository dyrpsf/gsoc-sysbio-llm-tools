# Neo4JSBML Graph Query Skills

## Purpose
Query SBML metabolic networks loaded into Neo4j (`neo4j:5.26` + APOC via `brsynth/neo4jsbml`) for fast structural exploration, neighborhood tracing, and cross-reaction pathfinding.

## Schema & Naming Conventions (`PathwayModelisation-2.0.2`)
* **Primary Node Labels:** `Species` (metabolites—**do not** query `:Metabolite`), `Reaction`, `Compartment`, `GeneProduct`.
* **SBML ID Prefixes:** COBRApy-exported SBML IDs use `R_` for reactions, `M_` for species, and `G_` for genes (e.g., `R_PFK`, `M_atp_c`, `G_b0008`). Strip or add prefixes when cross-referencing with `cobrapy-mcp`.
* **Key Relationships:** `IS_REACTANT`, `HAS_PRODUCT`, `IS_IMPLIED` (gene-to-reaction links).

## Safe Query Pattern
Use read-only Cypher queries and always bound result size with `LIMIT`:

```cypher
MATCH (r:Reaction)-[:IS_REACTANT|HAS_PRODUCT]-(s:Species)
WHERE r.id IN ['R_THD2', 'R_NADTRHD']
RETURN r.id, labels(s), s.id
LIMIT 25
```

## Critical Limitations (When to Switch to COBRApy)
* **Flattened Boolean GPR Logic:** `neo4jsbml` maps genes onto reactions via flat `IS_IMPLIED` edges and collapses repeated gene references during `MERGE`, losing Boolean `AND` / `OR` distinctions. **Never decide gene essentiality or knockouts from Neo4j**—always use `cobrapy-mcp` (`get_reaction_info` and `gene_knockout`).
* **No Flux or Thermodynamic State:** Neo4j stores static topology only; run FBA, FVA, and EGC checks via `cobrapy-mcp`.
* **Read-Only Discipline:** Do not execute `CREATE`, `MERGE`, `SET`, or `DELETE` statements during analysis workflows.