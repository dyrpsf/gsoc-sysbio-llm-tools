"""COBRApy FastMCP Server — thin adapter over sysbio_drylab."""

from __future__ import annotations

import os
from typing import Any

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from sysbio_drylab.adapters import CobrapyToolHandler

mcp = FastMCP("cobrapy-mcp")
handler = CobrapyToolHandler()


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> JSONResponse:
    """Health check endpoint for Docker."""
    return JSONResponse(
        {
            "status": "healthy",
            "service": "cobrapy-mcp",
            "version": "0.2.0",
            "cached_models": handler.cached_model_count(),
        }
    )


@mcp.custom_route("/models", methods=["GET"])
async def list_cached_models(request: Request) -> JSONResponse:
    """List all cached models."""
    return JSONResponse(handler.list_cached_models())


@mcp.custom_route("/models/{model_id}", methods=["DELETE"])
async def delete_cached_model(request: Request) -> JSONResponse:
    """Remove a model from the in-memory cache."""
    model_id = request.path_params.get("model_id", "")
    result = handler.delete_cached_model(model_id)
    status_code = 200 if result.get("success") else 404
    return JSONResponse(result, status_code=status_code)


@mcp.tool()
def load_model_endpoint(model_id: str, model_path: str | None = None) -> dict[str, Any]:
    """Load an SBML model from disk or a built-in COBRApy model ID into cache."""
    return handler.load_model(model_id=model_id, model_path=model_path)


@mcp.tool()
def get_model_stats(model_id: str) -> dict[str, Any]:
    """Get basic structural statistics about a loaded metabolic model."""
    return handler.get_model_stats(model_id=model_id)


@mcp.tool()
def optimize_model(model_id: str, flux_sample_size: int = 10) -> dict[str, Any]:
    """Run FBA optimization with strict 0.0 and non-optimal solver guards."""
    return handler.optimize_model(model_id=model_id, flux_sample_size=flux_sample_size)


@mcp.tool()
def get_reaction_info(model_id: str, reaction_id: str) -> dict[str, Any]:
    """Get stoichiometry, bounds, and gene-reaction rule metadata for a reaction."""
    return handler.get_reaction_info(model_id=model_id, reaction_id=reaction_id)


@mcp.tool()
def run_fva(
    model_id: str,
    reaction_ids: list[str] | None = None,
    fraction_of_optimum: float = 1.0,
) -> dict[str, Any]:
    """Run Flux Variability Analysis on specified reactions (or first 10)."""
    return handler.run_fva(
        model_id=model_id,
        reaction_ids=reaction_ids,
        fraction_of_optimum=fraction_of_optimum,
    )


@mcp.tool()
def gene_knockout(
    model_id: str,
    gene_id: str,
    essentiality_threshold: float = 0.01,
    check_growth: bool = True,
) -> dict[str, Any]:
    """Simulate a single-gene knockout with status checks and non-growth support."""
    return handler.gene_knockout(
        model_id=model_id,
        gene_id=gene_id,
        essentiality_threshold=essentiality_threshold,
        check_growth=check_growth,
    )


@mcp.tool()
def detect_model_egcs(model_id: str, max_cycle_reactions: int = 10) -> dict[str, Any]:
    """Detect spurious energy-generating cycles (ATP, NADH, NADPH, PROTON)."""
    return handler.detect_egcs(
        model_id=model_id,
        max_cycle_reactions=max_cycle_reactions,
    )


@mcp.tool()
def run_model_qc(
    model_id: str,
    check_growth: bool = True,
    min_annotation_coverage: float = 0.8,
    max_items: int = 5,
) -> dict[str, Any]:
    """Run prioritized QC (EGCs, growth/ATPM, annotations) and return LLM-ready feedback."""
    return handler.run_model_qc(
        model_id=model_id,
        check_growth=check_growth,
        min_annotation_coverage=min_annotation_coverage,
        max_items=max_items,
    )


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "sse")
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        host = os.getenv("HOST", "0.0.0.0")
        port = int(os.getenv("PORT", "5001"))
        mcp.run(transport=transport, host=host, port=port)
