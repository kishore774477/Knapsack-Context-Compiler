"""A question-answering benchmark that writes itself from the chunks, and the A/B and budget-sweep machinery around it.

Questions come from structure, not from a hand-written list, so the same code works on any folder:

    const      "What is the value of MAX_RETRIES in the payments module?"        evidence: the module's settings (or the docs table)
    multihop   "What is the default timeout of get_payment() in payments?"       evidence: the function AND the setting it reads
    signature  "Which parameters does validate_invoice() accept?"                evidence: the function
    faq        a question from a docs FAQ                                         evidence: that docs section
    tool       "Which tool would an agent use to create a new payment record?"   evidence: the tool (its outline is enough)
    memory     "What did the user say about deployment windows?"                 evidence: that note

Each question lists *evidence groups*: a group is satisfied by any one of its chunks at the required resolution.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .corpus import Workspace
from .pack import Packed, pack
from .rank import Scores, index_for
from .reader import PROFILES, ClaudeReader, read
from .solve import Selection, build_pool, solve

COUNTS = {"const": 10, "multihop": 12, "signature": 4, "faq": 8, "tool": 8, "memory": 6}
SWEEP_BUDGETS = [1000, 2000, 4000, 8000, 16000, 32000, 64000]


@dataclass
class Question:
    id: str
    type: str
    text: str
    answer: str
    needs: list = field(default_factory=list)       # [{"any_of": [chunk ids], "level": "full" | "skeleton"}]

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _resolve(ws, f, name):
    """The (head chunk, constant name, value) behind a name a function uses: its own module's settings or an import."""
    heads = {c.module: c for c in ws.chunks if c.kind == "code" and c.name == "head" and c.path.endswith(".py")}
    own = heads.get(f.module)
    if own and name in own.meta.get("constants", {}):
        return own, name, own.meta["constants"][name]
    imp = f.meta.get("imports", {}).get(name)
    if imp:
        h = heads.get(imp[0])
        if h and imp[1] in h.meta.get("constants", {}):
            return h, imp[1], h.meta["constants"][imp[1]]
    return None


def _is_test(path: str) -> bool:
    parts = path.replace("\\", "/").lower().split("/")
    return any(p in ("tests", "test", "__tests__") for p in parts[:-1]) or parts[-1].startswith("test_") or parts[-1].endswith("_test.py") or parts[-1] == "conftest.py"


def generate_questions(ws: Workspace, n: int | None = None, seed: int = 7) -> list[Question]:
    rng = random.Random(seed)
    docs_tab: dict = {}
    for c in ws.chunks:
        if c.kind == "docs" and c.meta.get("table"):
            for k, v in c.meta["table"].items():
                docs_tab[(c.module, k)] = (c.id, v)
    # questions come from product code: test files hold fixtures and throw-away constants nobody would ask about
    prod = [c for c in ws.chunks if not _is_test(c.path)]
    heads = [c for c in prod if c.kind == "code" and c.name == "head" and c.meta.get("constants")]
    funcs = [c for c in prod if c.kind == "code" and c.meta.get("kind") == "function" and not c.name.startswith("_")]
    out: dict[str, list[Question]] = {k: [] for k in COUNTS}

    consts = [(h, k, v) for h in heads for k, v in h.meta["constants"].items()]
    rng.shuffle(consts)
    for h, name, val in consts[:COUNTS["const"]]:
        any_of = [h.id]
        dup = docs_tab.get((h.module, name))
        if dup and str(dup[1]) == str(val):
            any_of.append(dup[0])
        out["const"].append(Question("", "const", f"What is the value of {name} in the {h.module} module?", str(val), [{"any_of": any_of, "level": "full"}]))

    hops = []
    for f in funcs:
        for param, (kind, val) in f.meta.get("defaults", {}).items():
            if kind == "name":
                r = _resolve(ws, f, val)
                if r:
                    hops.append((f, param, r))
    rng.shuffle(hops)
    used = set()
    for f, param, (h, nm, val) in hops:
        if f.id in used or len(out["multihop"]) >= COUNTS["multihop"]:
            continue
        used.add(f.id)
        any_of = [h.id]
        dup = docs_tab.get((h.module, nm))
        if dup and str(dup[1]) == str(val):
            any_of.append(dup[0])
        out["multihop"].append(Question("", "multihop", f"What is the default {param.replace('_', ' ')} of {f.name}() in the {f.module} module?", str(val),
                                        [{"any_of": [f.id], "level": "full"}, {"any_of": any_of, "level": "full"}]))

    rest = [f for f in funcs if f.id not in used and f.meta.get("params")]
    rng.shuffle(rest)
    for f in rest[:COUNTS["signature"]]:
        out["signature"].append(Question("", "signature", f"Which parameters does {f.name}() in the {f.module} module accept?", ", ".join(f.meta["params"]),
                                         [{"any_of": [f.id], "level": "full"}]))

    faqs = [c for c in ws.chunks if c.kind == "docs" and c.meta.get("faq")]
    rng.shuffle(faqs)
    for c in faqs[:COUNTS["faq"]]:
        out["faq"].append(Question("", "faq", c.meta["faq"]["q"], c.meta["faq"]["a"], [{"any_of": [c.id], "level": "full"}]))

    tools = [c for c in ws.chunks if c.kind == "tool" and c.meta.get("description")]
    rng.shuffle(tools)
    for c in tools[:COUNTS["tool"]]:
        d = c.meta["description"].rstrip(".")
        out["tool"].append(Question("", "tool", f"Which tool would an agent use to {d[:1].lower() + d[1:]}?", c.meta["tool_name"], [{"any_of": [c.id], "level": "skeleton"}]))

    mems = [c for c in ws.chunks if c.kind == "memory" and c.meta.get("topic")]
    rng.shuffle(mems)
    for c in mems[:COUNTS["memory"]]:
        out["memory"].append(Question("", "memory", f"What did the user say about {c.meta['topic']}?", c.meta["note"], [{"any_of": [c.id], "level": "full"}]))

    qs = [q for k in COUNTS for q in out[k]]
    rng.shuffle(qs)
    if n:
        qs = qs[:n]
    for i, q in enumerate(qs, 1):
        q.id = f"q{i}"
    return qs


STRATEGY_LABEL = {"all": "Dump everything", "topk": "Naive top-k", "density": "Greedy by density", "dp": "Exact DP (additive)", "synergy": "Knapsack"}


class Benchmark:
    def __init__(self, ws: Workspace, questions: list[Question] | None = None):
        self.ws = ws
        self.questions = questions if questions is not None else generate_questions(ws)
        self.by_id = {q.id: q for q in self.questions}
        self.idx = index_for(ws)
        self._qkey = hash(tuple(q.text for q in self.questions))          # results are cached on the workspace: key them by the question set too

    def scores(self, text: str) -> Scores:
        key = ("scores", text)
        if key not in self.ws.cache:
            self.ws.cache[key] = self.idx.score(text)
        return self.ws.cache[key]

    def pool(self, text: str):
        key = ("pool", text)
        if key not in self.ws.cache:
            self.ws.cache[key] = build_pool(self.ws, self.scores(text))
        return self.ws.cache[key]

    def compile(self, text: str, solver: str, budget: int, allow_skeleton: bool = True, order: str = "edges") -> tuple[Selection, Packed]:
        sel = solve(self.ws, self.scores(text), budget, solver, allow_skeleton, pool=None if solver == "all" else self.pool(text))
        return sel, pack(self.ws, sel, order)

    # ------------------------------------------------------------------ A/B
    def evaluate(self, strategies: list[dict], readers=("sim-distractible", "sim-focused"), order: str = "edges", questions: list[Question] | None = None) -> dict:
        qs = questions if questions is not None else self.questions
        out = []
        for s in strategies:
            rows, toks = [], []
            acc = {r: [] for r in readers}
            cost = {r: [] for r in readers}
            ctx = []
            for q in qs:
                sel, packed = self.compile(q.text, s["solver"], s["budget"], s.get("allow_skeleton", True), order)
                toks.append(packed.tokens)
                rd = {r: read(PROFILES[r], packed, q) for r in readers}
                for r in readers:
                    acc[r].append(rd[r]["p"])
                    cost[r].append(rd[r]["cost"])
                first = rd[readers[0]]
                ctx.append(first["in_context"])
                rows.append({"id": q.id, "in_context": first["in_context"], "p": {r: rd[r]["p"] for r in readers}})
            n = max(len(qs), 1)
            out.append({"key": s.get("key", s["solver"]), "label": s.get("label", STRATEGY_LABEL[s["solver"]]), "solver": s["solver"], "budget": s["budget"],
                        "tokens": round(sum(toks) / n), "in_context": round(sum(ctx) / n, 4), "accuracy": {r: round(sum(acc[r]) / n, 4) for r in readers},
                        "cost": {r: sum(cost[r]) / n for r in readers}, "per_question": rows})
        return {"n": len(qs), "readers": list(readers), "order": order, "strategies": out, "total_tokens": self.ws.total_tokens}

    def ab(self, budget: int, order: str = "edges", n: int | None = None) -> dict:
        qs = self.questions[:n] if n else self.questions
        key = ("ab", budget, order, tuple(q.text for q in qs))
        if key not in self.ws.cache:
            self.ws.cache[key] = self.evaluate([{"key": "all", "solver": "all", "budget": self.ws.total_tokens, "label": f"Dump everything ({round(self.ws.total_tokens / 1000)}k)"},
                                                {"key": "topk", "solver": "topk", "budget": budget, "label": f"Naive top-k @ {budget // 1000}k"},
                                                {"key": "synergy", "solver": "synergy", "budget": budget, "label": f"Knapsack @ {budget // 1000}k"}], order=order, questions=qs)
        return self.ws.cache[key]

    def sweep(self, budgets=None, solvers=("topk", "density", "synergy"), order: str = "edges") -> dict:
        budgets = list(budgets or SWEEP_BUDGETS)
        key = ("sweep", tuple(budgets), tuple(solvers), order, self._qkey)
        if key in self.ws.cache:
            return self.ws.cache[key]
        readers = list(PROFILES)
        series = {}
        for sv in solvers:
            series[sv] = {"label": STRATEGY_LABEL[sv], "in_context": [], "tokens": [], "accuracy": {r: [] for r in readers}}
            for b in budgets:
                ev = self.evaluate([{"solver": sv, "budget": b}], readers=readers, order=order)["strategies"][0]
                series[sv]["in_context"].append(ev["in_context"])
                series[sv]["tokens"].append(ev["tokens"])
                for r in readers:
                    series[sv]["accuracy"][r].append(ev["accuracy"][r])
        dump = self.evaluate([{"solver": "all", "budget": self.ws.total_tokens}], readers=readers)["strategies"][0]
        res = {"budgets": budgets, "series": series, "dump": {"tokens": dump["tokens"], "in_context": dump["in_context"], "accuracy": dump["accuracy"]}, "readers": readers}
        self.ws.cache[key] = res
        return res

    # ------------------------------------------------------------------ real model
    def ab_claude(self, reader: ClaudeReader, budget: int, n: int = 8, order: str = "edges") -> dict:
        qs = self.questions[:n]
        rows = []
        for sv, b in (("all", self.ws.total_tokens), ("topk", budget), ("synergy", budget)):
            right, toks = 0, 0
            per = []
            for q in qs:
                sel, packed = self.compile(q.text, sv, b, True, order)
                reply, used = reader.answer(q, packed.text)
                ok = reader.correct(q, reply)
                right += ok
                toks += used or packed.tokens
                per.append({"id": q.id, "ok": ok, "reply": reply[:120]})
            rows.append({"key": sv, "label": STRATEGY_LABEL[sv], "accuracy": right / len(qs), "tokens": round(toks / len(qs)), "cost": toks / len(qs) * reader.price_in / 1e6, "per_question": per})
        return {"reader": reader.name, "n": len(qs), "budget": budget, "strategies": rows}
