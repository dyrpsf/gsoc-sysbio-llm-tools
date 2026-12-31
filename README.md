# SysBio LLM Tools — Modular Dry Lab & MCP Framework

This repository provides a modular, deterministic systems biology toolkit and Model Context Protocol (MCP) infrastructure for the GSoC project: **"Provide established Metabolic Systems Biology tooling for reconstruction and analysis for LLMs."**

Rather than letting LLMs guess metabolic fluxes or edit raw multi-megabyte SBML XML files directly, this project exposes verifiable Genome-Scale Metabolic Model (GEM) operations through:
- A shared, pure-Python **`sysbio_drylab`** core (FBA, FVA, Boolean-GPR knockouts, EGC detection, prioritized QC feedback, closed-loop remediation, and objective benchmarks)
- Dual-mode **FastMCP** servers (`sse` for Docker microservices, `stdio` for local CLI/agent clients)
- Grounded, CI-verified **`SKILLS.md`** workflow guides
- Optional **Neo4j (`neo4jsbml`)** graph exploration for network topology

---

## Architecture

```text
  LLM Agent / Proposer (Gemini, OpenAI, Ollama, or Offline Heuristic)
          │                                         ▲
          │  Compact P1/P2 QC + Antimony-style      │  JSON Reaction-Bound
          │  Reaction Context (99.5%–99.99% smaller)│  Edits + Retry Feedback
          ▼                                         │
  ┌──────────────────────────────────────────────────────────────────┐
  │        Closed-Loop Dry Lab Harness (sysbio_drylab/harness)       │
  │   Detect ──▶ Compress ──▶ Propose ──▶ Patch ──▶ Reassess/Critic  │
  └───────────────────────────────┬──────────────────────────────────┘
                                  │
          ┌───────────────────────┴───────────────────────┐
          ▼                                               ▼
  ┌───────────────────────────┐             ┌───────────────────────────┐
  │   FastMCP Adapters (SSE / │             │  Grounded SKILLS.md Docs  │
  │   stdio) & Docker Compose │             │  (AST-verified against    │
  │  • cobrapy-mcp  (:5001)   │             │   live @mcp.tool() APIs)  │
  │  • memote-mcp   (:5002)   │             └───────────────────────────┘
  │  • neo4j:5.26   (:7474)   │
  └─────────────┬─────────────┘
                ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │                 sysbio_drylab Core Package                       │
  │  cobrapy_ops │ qc_feedback │ memote_parser │ benchmark │ genome_scale
  └──────────────────────────────────────────────────────────────────┘
```

### Key Scientific & Engineering Safeguards
* **`0.0` vs. `None`/`NaN` Solver Integrity:** Explicitly distinguishes valid optimal `0.0` growth (e.g., lethal knockouts) from non-optimal (`infeasible`, `unbounded`, `time_limit`) or non-finite solves (`NaN`/`±inf`).
* **Non-Growth Model Support:** `check_growth=False` disables bacterial biomass essentiality assumptions for human/tissue models.
* **Prioritized EGC-First QC:** `P1_EGC` (closed-uptake `ATP`/`NADH`/`NADPH`/`PROTON` dissipation + pFBA minimal cycle isolation) → `P2_GROWTH_ATPM` (growth plausibility & `ATPM` maintenance integrity) → `P3_ANNOTATION`.
* **Anti-Cheating Critic Guard:** Rejects hallucinated reaction/gene IDs and lazy patches (such as knocking out `ATPS4r`/`ATPS4rpp` to mask an EGC at the expense of wild-type growth).
* **Lightweight Container Isolation:** Pure-stdlib `sysbio_drylab/memote_parser.py` allows `memote-mcp` to run without installing `cobra`.

---

## Verified Benchmark Results

All evaluation artifacts are exported in `benchmarks/`.

### 1. Objective Grader Calibration (Oracle vs. Lazy Baseline)
| Benchmark Suite | Model Scale | Tasks | Oracle Policy | Lazy / Naive Baseline |
| :--- | :--- | :---: | :---: | :---: |
| Core (`e_coli_core`) | 95 rxns, 72 mets, 137 genes | 7 | **7/7 (100.0%)** | 2/7 (28.6%) |
| Genome-Scale (`iJO1366`) | 2,583 rxns, 1,805 mets, 1,367 genes | 5 | **5/5 (100.0%)** | 1/5 (20.0%) |

### 2. Closed-Loop QC Remediation & SBML Context Compression
| Suite | Proposer | QC Pass Rate | LLM Calls | Total Tokens | API / Parse Errors | SBML Compression |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `e_coli_core` | Offline Heuristic | **5/5 (100.0%)** | — | — | — | **199.6x–855.5x** (99.50%–99.88%) |
| `e_coli_core` | `gemini-3.5-flash-lite` | **5/5 (100.0%)** | 3 | 3,249 | 0 / 0 | **199.6x–855.5x** (99.50%–99.88%) |
| `iJO1366` (9.89 MB XML) | Offline Heuristic | **4/4 (100.0%)** | — | — | — | **5,960.6x–82,454.9x** (99.98%–100.0%) |
| `iJO1366` (9.89 MB XML) | `gemini-3.5-flash-lite` | **4/4 (100.0%)** | 3 | 3,414 | 0 / 0 | **5,960.6x–82,454.9x** (99.98%–100.0%) |
| `iJO1366` (9.89 MB XML) | `gemini-3.8-flash` (low) | 2/4 (50.0%) | 3 | 2,008 | 2 timeouts / 0 | 5,960.6x–82,454.9x (99.98%–100.0%) |
| `compound_draft` (`e_coli_core` + `iJO1366`) | Offline Heuristic | 2/2 (100.0%) | — | — | — | 3 iters/task (0.30s / 7.59s) |
| `compound_draft` (`e_coli_core` + `iJO1366`) | `gemini-3.5-flash-lite` | 2/2 (100.0%) | 4 | 5,777 | 0 / 0 | 2 iters/task (6.42s / 10.34s) |

*Key finding:* Compressing 9.89 MB `iJO1366` SBML XML (~2.47M estimated tokens) down to 30–415 compact tokens enables lightweight models (`gemini-3.5-flash-lite`) to remediate genome-scale EGCs and `ATPM` defects in 1 iteration per task, whereas heavier thinking models can hit 90 s read timeouts even at `low` reasoning effort.

---

## Repository Layout

```text
gsoc-sysbio-llm-tools/
├── sysbio_drylab/              # Modular Dry Lab core package
│   ├── cobrapy_ops.py          # Safe FBA, FVA, stats, and Boolean-GPR knockouts
│   ├── qc_feedback.py          # Closed-uptake EGC detection & prioritized QC Critic
│   ├── memote_parser.py        # Pure-stdlib MEMOTE JSON filter & prioritizer
│   ├── adapters.py             # Stateful handler bridging core ops to FastMCP
│   ├── benchmark.py            # 7-task e_coli_core mechanistic benchmark & grader
│   ├── harness.py              # Closed-loop Detect-Propose-Patch-Reassess loop
│   ├── llm_proposer.py        # Provider-agnostic OpenAI-compat LLM proposer & CLI
│   ├── genome_scale.py        # 2,583-reaction iJO1366 genome-scale stress suite
│   └── remediate.py           # End-to-end SBML/JSON remediation CLI & compound draft suite
├── mcp-servers/
│   ├── cobrapy-server/         # FastMCP server (8 tools; sse & stdio transport)
│   └── memote-server/          # Lightweight FastMCP MEMOTE filter (no cobra dep)
├── mcp_server_core/            # Central orchestrator scaffold
├── skills/                     # Compact, CI-verified SKILLS.md workflow guides
│   ├── cobrapy/
│   ├── memote/
│   ├── neo4jsbml/
│   ├── carveme/
│   ├── cytoscape/
│   └── refinegems/
├── benchmarks/                 # Exported JSON reports & Markdown scorecards
├── tests/                     # 77 automated pytest tests (CI on Python 3.11 & 3.13)
├── docker-compose.yml          # Unified Docker stack (Neo4j, orchestrator, MCPs)
└── pyproject.toml
```

---

## Quick Start

### 1. Local Python Development & Test Suite
```bash
python -m venv .venv
# Activate venv, then install core + dev dependencies:
pip install -e ".[dev]"
pytest -v
```

### 2. Run Offline Benchmarks & Closed-Loop Harness
```bash
# Core e_coli_core oracle vs. lazy baseline calibration
python -m sysbio_drylab.benchmark

# Closed-loop heuristic remediation on e_coli_core, iJO1366 & compound multi-defect drafts
python -m sysbio_drylab.llm_proposer --heuristic --export-dir benchmarks
python -m sysbio_drylab.genome_scale --measure-compression --export-dir benchmarks
python -m sysbio_drylab.remediate --compound-suite --export-dir benchmarks

# Remediate an external SBML/JSON model file (.xml, .sbml, .xml.gz, .json) without mutating the input
python -m sysbio_drylab.remediate --input draft.xml.gz --output repaired.xml --report-out audit.json
```

### 3. Run Live LLM Evaluation (Gemini, OpenAI, or Local Ollama)
```bash
# Gemini (defaults to gemini-3.5-flash-lite)
export GEMINI_API_KEY="your-key"
python -m sysbio_drylab.llm_proposer --live --export-dir benchmarks
python -m sysbio_drylab.genome_scale --live --measure-compression --export-dir benchmarks
python -m sysbio_drylab.remediate --compound-suite --live --export-dir benchmarks

# Local Ollama example
export LLM_API_KEY="ollama"
python -m sysbio_drylab.llm_proposer --live --base-url http://localhost:11434/v1 --model qwen2.5:7b
```

### 4. Docker Compose Microservices (`sse`) or Local `stdio`
```bash
# Start containerized stack (COBRApy on :5001, MEMOTE on :5002, Neo4j on :7474)
docker compose up --build -d cobrapy-mcp memote-mcp neo4j

# Or run either FastMCP adapter directly over stdio (e.g., for OpenCode / MCP clients)
MCP_TRANSPORT=stdio python mcp-servers/cobrapy-server/server.py
```

See `QUICKSTART.md` for additional Docker and Neo4j configuration details.

---

## Community Roadmap

- [x] Modular `sysbio_drylab` Dry Lab core with `0.0`/`None` guards and non-growth model support
- [x] Dual-mode FastMCP migration (`cobrapy-mcp` + lightweight `memote-mcp`) with verified Docker builds
- [x] CI-grounded `SKILLS.md` workflow guides (`cobrapy`, `memote`, `neo4jsbml`)
- [x] Objective COBRApy benchmarks (`e_coli_core` + `iJO1366`) and closed-loop LLM harness
- [x] End-to-end SBML/JSON file remediation CLI (`sysbio_drylab.remediate`) & shadowed multi-EGC compound draft suite
- [ ] Uncurated draft SBML benchmark fixtures (CarveMe / BiGG draft reconstructions)
- [ ] MCP wrappers for CarveMe (async reconstruction), refineGEMs (curation), and Cytoscape (visualization)

## Notes

- Reproducible JSON reports and Markdown scorecards for `e_coli_core`, `iJO1366`, and compound multi-defect drafts are stored in `benchmarks/`.
- CI (`.github/workflows/ci.yml`) validates formatting (`black`), linting (`ruff`), AST-verified `SKILLS.md` tool alignment, and all 77 `pytest` tests on Python 3.11 and 3.13.