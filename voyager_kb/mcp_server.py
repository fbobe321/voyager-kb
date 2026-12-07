"""Locally-runnable MCP server exposing the Voyager KB to AI agents.

Run (stdio):  python -m voyager_kb.mcp_server
Env: VOYAGER_KB_REPO (default fbobe3/voyager-kb)

Exposes one tool, `voyager_kb_search`, returning validated scientific records
(finding, evidence, stats, source/DOI, limitations, related/contradictory links).
The KB is loaded lazily from the public Hugging Face dataset on first query.
"""
import os, json
from .lib import VoyagerKB

REPO = os.environ.get("VOYAGER_KB_REPO", "fbobe3/voyager-kb")
_kb = None


def _get_kb():
    global _kb
    if _kb is None:
        _kb = VoyagerKB.from_hf(REPO)
    return _kb


def _make_server():
    # mcp 2.x renamed FastMCP -> MCPServer; support both.
    try:
        from mcp.server.mcpserver import MCPServer as _Server  # mcp >= 2
    except Exception:
        from mcp.server.fastmcp import FastMCP as _Server       # mcp < 2
    return _Server("voyager-kb")


def _run():
    mcp = _make_server()

    @mcp.tool()
    def voyager_kb_search(query: str, k: int = 5, evidence_class: str = "") -> str:
        """Search the Voyager scientific knowledge base (whole-brain-emulation /
        neural reconstruction). Returns up to k validated records as JSON, each with
        finding, supporting_evidence (n/effect/CI), methodology, limitations, source
        reference (DOI/dataset accession), confidence, and related/contradictory ids.
        Optionally filter by evidence_class
        (voyager-finding|established-literature|hypothesis|speculative)."""
        kb = _get_kb()
        hits = kb.search(query, k=k, evidence_class=(evidence_class or None))
        return json.dumps([{"score": h["score"], **h["record"]} for h in hits], indent=1)

    mcp.run()


if __name__ == "__main__":
    _run()
