"""Turn a selection into the actual context: order the chunks, render them, count the tokens.

Order matters because models attend best to the start and end of a long context. ``edges`` puts the strongest chunks
first and last and the weakest in the middle; ``relevance`` and ``file`` are there for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

from .corpus import Workspace
from .solve import Selection

ORDERS = ("edges", "relevance", "file")


@dataclass
class Packed:
    items: list           # [{id, variant, tokens, start, end, rel}]
    tokens: int
    text: str
    order: str

    def to_dict(self, with_text: bool = True) -> dict:
        d = {"items": self.items, "tokens": self.tokens, "order": self.order}
        if with_text:
            d["text"] = self.text
        return d


def order_picks(ws: Workspace, picks: list, mode: str) -> list:
    if mode == "file":
        file_pos = {}
        for c in ws.chunks:
            file_pos.setdefault(c.path, len(file_pos))
        return sorted(picks, key=lambda p: (file_pos[ws.by_id[p.id].path], ws.by_id[p.id].line))
    by_rel = sorted(picks, key=lambda p: (-p.rel, p.order))
    if mode == "relevance":
        return by_rel
    if mode == "edges":
        front, back = [], []
        for i, p in enumerate(by_rel):
            (front if i % 2 == 0 else back).append(p)
        return front + back[::-1]
    raise ValueError(f"unknown order '{mode}'")


def pack(ws: Workspace, selection: Selection, order: str = "edges") -> Packed:
    mode = "file" if selection.solver == "all" else order
    items, parts, pos = [], [], 0
    for p in order_picks(ws, selection.picks, mode):
        c = ws.by_id[p.id]
        text = c.render(p.variant)
        t = c.skel_tokens if p.variant == "skeleton" and c.skel_tokens is not None else c.tokens
        items.append({"id": p.id, "variant": p.variant, "tokens": t, "start": pos, "end": pos + t, "rel": round(p.rel, 3)})
        parts.append(text)
        pos += t
    return Packed(items, pos, "".join(parts), mode)
