"""Knapsack: choose exactly which files, docs, notes and tool schemas go into a context window, under a token budget.

    from knapsack import Workspace, compile_context
    ws = Workspace.from_folder("my-repo")
    result = compile_context(ws, "What is the default timeout of fetch_report()?", budget=4000)
    print(result["tokens"], "tokens")      # <= 4000, guaranteed
    print(result["context"])               # paste this into the prompt
    for item in result["manifest"]:        # and why each piece is there
        print(item["id"], item["variant"], item["why"])
"""
from __future__ import annotations

from .corpus import Workspace
from .pack import pack
from .rank import index_for
from .solve import solve

__version__ = "0.1.0"
__all__ = ["Workspace", "compile_context", "__version__"]


def compile_context(ws: Workspace, task: str, budget: int = 8000, solver: str = "synergy", allow_outlines: bool = True, order: str = "edges") -> dict:
    """Pick the best chunks for ``task`` that fit in ``budget`` tokens and render them as one context string."""
    sel = solve(ws, index_for(ws).score(task), budget, solver, allow_outlines)
    packed = pack(ws, sel, order)
    why = {p.id: p for p in sel.picks}
    manifest = [{"id": it["id"], "variant": it["variant"], "tokens": it["tokens"], "relevance": it["rel"], "why": why[it["id"]].why} for it in packed.items]
    return {"context": packed.text, "tokens": packed.tokens, "budget": budget, "solver": solver, "manifest": manifest, "excluded": sel.excluded,
            "dump_tokens": ws.total_tokens}
