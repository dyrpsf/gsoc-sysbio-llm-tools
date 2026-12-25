"""Automated grounding and token-discipline checks for SKILLS.md files."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_mcp_tool_names(server_path: Path) -> set[str]:
    """Extract all function names decorated with @mcp.tool() using AST."""
    tree = ast.parse(server_path.read_text(encoding="utf-8"))
    tool_names: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "mcp"
                and target.attr == "tool"
            ):
                tool_names.add(node.name)

    return tool_names


class TestSkillsDocumentation:
    def test_cobrapy_skills_matches_exposed_mcp_tools_and_safety_rules(self):
        server_path = REPO_ROOT / "mcp-servers" / "cobrapy-server" / "server.py"
        skills_text = (REPO_ROOT / "skills" / "cobrapy" / "SKILLS.md").read_text(
            encoding="utf-8"
        )

        exposed_tools = _extract_mcp_tool_names(server_path)
        assert exposed_tools, "Expected at least one @mcp.tool() in cobrapy server"

        missing = [tool for tool in sorted(exposed_tools) if tool not in skills_text]
        assert not missing, f"Undocumented cobrapy MCP tools: {missing}"

        # Ensure stale legacy Flask endpoints are gone
        assert "POST /tools/" not in skills_text
        # Ensure core scientific/safety rules are documented
        assert "0.0" in skills_text
        assert "check_growth=False" in skills_text
        assert "P1_EGC" in skills_text

    def test_memote_skills_matches_exposed_mcp_tools_and_priority_schema(self):
        server_path = REPO_ROOT / "mcp-servers" / "memote-server" / "server.py"
        skills_text = (REPO_ROOT / "skills" / "memote" / "SKILLS.md").read_text(
            encoding="utf-8"
        )

        exposed_tools = _extract_mcp_tool_names(server_path)
        assert "filter_memote_report" in exposed_tools

        missing = [tool for tool in sorted(exposed_tools) if tool not in skills_text]
        assert not missing, f"Undocumented memote MCP tools: {missing}"

        assert "P1_EGC" in skills_text
        assert "P2_GROWTH_ATPM" in skills_text
        assert "P3_ANNOTATION" in skills_text
        assert "overall_status" in skills_text

    def test_neo4jsbml_skills_uses_valid_schema_and_gpr_warning(self):
        skills_text = (REPO_ROOT / "skills" / "neo4jsbml" / "SKILLS.md").read_text(
            encoding="utf-8"
        )

        assert "Species" in skills_text
        assert "Reaction" in skills_text
        assert "GeneProduct" in skills_text
        assert "R_" in skills_text and "M_" in skills_text and "G_" in skills_text
        assert "MATCH (m:Metabolite" not in skills_text
        assert "GPR" in skills_text
        assert "cobrapy-mcp" in skills_text

    def test_core_skills_stay_within_compact_token_budget(self):
        for rel_path in (
            "skills/cobrapy/SKILLS.md",
            "skills/memote/SKILLS.md",
            "skills/neo4jsbml/SKILLS.md",
        ):
            text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            word_count = len(text.split())
            assert word_count <= 450, (
                f"{rel_path} is {word_count} words (>450 limit); "
                "keep SKILLS.md concise to prevent agent token bloat."
            )
