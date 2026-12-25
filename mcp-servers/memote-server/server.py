"""MEMOTE FastMCP Server — thin adapter over sysbio_drylab.memote_parser."""

from __future__ import annotations

import os
from typing import Any

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from sysbio_drylab.memote_parser import parse_memote_report

mcp = FastMCP("memote-mcp")


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> JSONResponse:
    """Health check for Docker orchestration."""
    return JSONResponse(
        {
            "status": "healthy",
            "service": "memote-mcp-server",
            "version": "0.2.0",
        }
    )


@mcp.custom_route("/mcp/memote/filter", methods=["POST"])
async def filter_memote_route(request: Request) -> JSONResponse:
    """Legacy POST endpoint returning prioritized, context-safe MEMOTE feedback."""
    try:
        raw_report = await request.json()
        if not isinstance(raw_report, dict) or not raw_report:
            return JSONResponse({"error": "No JSON payload provided."}, status_code=400)

        max_items = int(request.query_params.get("max_items", "5"))
        optimized_report = parse_memote_report(raw_report, max_items=max_items)
        return JSONResponse({"status": "success", "data": optimized_report})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


@mcp.tool()
def filter_memote_report(raw_report: dict[str, Any], max_items: int = 5) -> dict[str, Any]:
    """Parse a raw MEMOTE JSON dict into prioritized, context-safe QC feedback."""
    try:
        return parse_memote_report(raw_report, max_items=max_items)
    except Exception as exc:
        return {"error": str(exc)}


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "sse")
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        host = os.getenv("HOST", "0.0.0.0")
        port = int(os.getenv("PORT", "5002"))
        mcp.run(transport=transport, host=host, port=port)
