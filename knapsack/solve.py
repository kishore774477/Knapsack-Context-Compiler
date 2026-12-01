"""The solvers: choose which chunks (and at which resolution) go into a token budget.

Every chunk is an item with up to three options: **leave out**, **outline** (a signature, a tool's name and description,
a heading and first sentence; cheap, partial value), **full text**. Choosing one option per item under a token budget is
a *multiple-choice knapsack*.

    all      everything, in file order (what a repo packer does)               ignores the budget
    topk     highest relevance first until full (naive RAG)                     ignores cost and overlap
    density  greedy by value per token, outlines allowed                        the textbook knapsack heuristic
    dp       exact dynamic programme on the same additive values                the upper bound for additive value
    synergy  greedy by *marginal* gain per token (Knapsack's default)           adds what additive models miss:
               * dependencies: a function is worth little without the settings it reads, and they are worth more
                 once it is in, so the two are pulled in together
               * redundancy: a near-duplicate of something already chosen adds little
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import Chunk, Workspace
from .rank import Index, Scores, index_for

SKEL_FRAC = {"code": 0.30, "docs": 0.35, "tool": 0.80, "memory": 0.0, "other": 0.30}
DEP_FLOOR, DEP_BONUS = 0.55, 0.45
REDUNDANCY = 0.8
SOLVERS = ("synergy", "dp", "density", "topk", "all")


@dataclass
class Cand:
    i: int
    c: Chunk
    rel: float
    v: float
    full: int
    skel: int | None
    sf: float
    deps: list = field(default_factory=list)       # [(pool position, weight)]
    users: list = field(default_factory=list)      # [(pool position, weight share)]


@dataclass
class Pick:
    id: str
    variant: str
    tokens: int
    value: float
    rel: float
    order: int
    gain: float
    density: float
    why: str
    completes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Selection:
    solver: str
    budget: int
    picks: list
    used: int
    objective: float
    additive: float
    excluded: list
    pool: int
    note: str = ""

    def to_dict(self) -> dict:
        return {"solver": self.solver, "budget": self.budget, "picks": [p.to_dict() for p in self.picks], "used": self.used,
                "objective": round(self.objective, 4), "additive": round(self.additive, 4), "excluded": self.excluded, "pool": self.pool, "note": self.note}


def build_pool(ws: Workspace, scores: Scores, size: int = 120) -> list[Cand]:
    idx = index_for(ws)
    ranked = sorted(range(idx.n), key=lambda i: -scores.rel[i])
    chosen = [i for i in ranked[:size] if scores.value(i) > 0]
    seen = set(chosen)
    for i in list(chosen):
        for d, w in idx.deps[i]:
            if d not in seen and w >= 0.5:
                seen.add(d)
                chosen.append(d)
    pos = {i: k for k, i in enumerate(chosen)}
    pool = []
    for i in chosen:
        c = ws.chunks[i]
        pool.append(Cand(i, c, scores.rel[i], scores.value(i), c.tokens, c.skel_tokens, SKEL_FRAC.get(c.kind, 0.3)))
    for k, cand in enumerate(pool):
        deps = [(pos[d], w) for d, w in idx.deps[cand.i] if d in pos and w >= 0.5]
        cand.deps = deps
        wsum = sum(w for _, w in deps) or 1.0
        for d, w in deps:
            pool[d].users.append((k, w / wsum))
    return pool


# ---------------------------------------------------------------------------- additive objective
def _base(c: Cand, state: int) -> float:
    return 0.0 if state == 0 else c.v * (c.sf if state == 1 else 1.0)


def additive_value(pool: list[Cand], state: list[int]) -> float:
    return sum(_base(c, s) for c, s in zip(pool, state))


def objective(pool: list[Cand], state: list[int], idx: Index) -> float:
    """Additive value, discounted for missing dependencies and for near-duplicates of higher-value chosen items."""
    total = 0.0
    chosen = [k for k, s in enumerate(state) if s]
    top = _top_values(pool)
    strong = [j for j in chosen if j in top]            # redundancy is only modelled among the strongest candidates (as in the greedy)
    for k in chosen:
        c = pool[k]
        f = 1.0
        if c.deps:
            cov = sum(w * (1.0 if state[d] == 2 else 0.3 if state[d] == 1 else 0.0) for d, w in c.deps) / sum(w for _, w in c.deps)
            f = DEP_FLOOR + DEP_BONUS * cov
        r = 0.0
        if k in top:
            for j in strong:
                if j != k and pool[j].c.kind == c.c.kind and pool[j].v > c.v:
                    r = max(r, _redundancy(idx.similarity(c.i, pool[j].i)))
        total += _base(c, state[k]) * f * (1 - REDUNDANCY * r)
    return total


def _top_values(pool: list[Cand], n: int = 40) -> set:
    return set(sorted(range(len(pool)), key=lambda k: -pool[k].v)[:n])


def _redundancy(sim: float) -> float:
    return max(0.0, min(1.0, (sim - 0.5) / 0.5))


# ---------------------------------------------------------------------------- the greedy solvers
def greedy(pool: list[Cand], budget: int, idx: Index, allow_skeleton: bool = True, synergy: bool = True) -> tuple[list[int], list[Pick]]:
    n = len(pool)
    state = [0] * n
    cost = [0] * n
    remaining = budget
    maxsim = [0.0] * n
    eligible = _top_values(pool) if synergy else set()
    picks: dict[int, Pick] = {}
    order = 0
    while True:
        best = None
        for k, c in enumerate(pool):
            if state[k] == 2 or c.v <= 0 and not (synergy and c.users):
                continue
            opts = []
            if state[k] == 0:
                opts.append((2, c.full))
                if allow_skeleton and c.skel is not None and c.sf > 0:
                    opts.append((1, c.skel))
            elif c.skel is not None:
                opts.append((2, c.full - c.skel))
            for new, dcost_eff in opts:
                if dcost_eff > remaining or dcost_eff <= 0:
                    continue
                gain = _base(c, new) - _base(c, state[k])
                f = 1.0
                bonus, completes = 0.0, []
                if synergy:
                    if c.deps:
                        cov = sum(w * (1.0 if state[d] == 2 else 0.3 if state[d] == 1 else 0.0) for d, w in c.deps) / sum(w for _, w in c.deps)
                        f = DEP_FLOOR + DEP_BONUS * cov
                    if k in eligible and state[k] == 0:
                        f *= 1 - REDUNDANCY * _redundancy(maxsim[k])
                    for m, share in c.users:
                        if state[m]:
                            part = (1.0 if new == 2 else 0.3) - (1.0 if state[k] == 2 else 0.3 if state[k] == 1 else 0.0)
                            b = DEP_BONUS * _base(pool[m], state[m]) * share * max(part, 0.0)
                            if b > 1e-9:
                                bonus += b
                                completes.append(pool[m].c.id)
                g = gain * f + bonus
                if g <= 1e-9:
                    continue
                d = g / dcost_eff
                if best is None or d > best[0] + 1e-12 or (abs(d - best[0]) <= 1e-12 and g > best[1]):
                    best = (d, g, k, new, dcost_eff, bonus, completes, f)
        if best is None:
            break
        d, g, k, new, dc, bonus, completes, f = best
        c = pool[k]
        was = state[k]
        state[k], cost[k] = new, cost[k] + dc
        remaining -= dc
        order += 1
        if new == 2 and was == 1:
            why = f"upgraded from the outline to the full text: worth {d:.4f} per extra token"
        elif new == 1:
            why = f"the full text ({c.full} tokens) is not worth it, but the outline ({c.skel} tokens) is"
        else:
            why = f"relevance {c.rel:.2f}, {dc} tokens: {d:.4f} value per token"
        if completes:
            why += f"; completes {len(completes)} chosen chunk{'s' if len(completes) != 1 else ''} that depend{'s' if len(completes) == 1 else ''} on it (+{bonus:.2f})"
        if f < 0.999 and c.deps:
            why += "; picked before the chunks it depends on (they follow if they fit)"
        picks[k] = Pick(c.c.id, "skeleton" if new == 1 else "full", cost[k], round(_base(c, new), 4), c.rel, order if k not in picks else picks[k].order,
                        round(g, 4), round(d, 5), why, completes)
        if was == 0 and synergy:
            for j in eligible:
                if j != k and state[j] == 0 and pool[j].c.kind == c.c.kind:
                    maxsim[j] = max(maxsim[j], idx.similarity(c.i, pool[j].i))
    return state, sorted(picks.values(), key=lambda p: p.order)


def exact(pool: list[Cand], budget: int, allow_skeleton: bool = True) -> list[int]:
    """Multiple-choice knapsack by dynamic programming on additive values (token costs rounded up to a quantum)."""
    q = max(1, -(-budget // 700))
    W = budget // q
    best = [0.0] * (W + 1)
    choice: list[bytearray] = []
    for c in pool:
        opts = [(2, -(-c.full // q), c.v)]
        if allow_skeleton and c.skel is not None and c.sf > 0:
            opts.append((1, -(-c.skel // q), c.v * c.sf))
        new = best[:]
        ch = bytearray(W + 1)
        for st, cq, val in opts:
            for w in range(cq, W + 1):
                cand = best[w - cq] + val
                if cand > new[w]:
                    new[w], ch[w] = cand, st
        best = new
        choice.append(ch)
    state = [0] * len(pool)
    w = W
    for k in range(len(pool) - 1, -1, -1):
        st = choice[k][w]
        state[k] = st
        if st:
            w -= -(-(pool[k].full if st == 2 else pool[k].skel) // q)
    return state


def topk(pool: list[Cand], budget: int) -> list[int]:
    state, remaining = [0] * len(pool), budget
    for k in sorted(range(len(pool)), key=lambda k: -pool[k].rel):
        if pool[k].full <= remaining:
            state[k] = 2
            remaining -= pool[k].full
    return state


# ---------------------------------------------------------------------------- entry point
def solve(ws: Workspace, scores: Scores, budget: int, solver: str = "synergy", allow_skeleton: bool = True, pool_size: int = 120, pool: list | None = None) -> Selection:
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver '{solver}' (choose from {', '.join(SOLVERS)})")
    idx = index_for(ws)
    if solver == "all":
        picks = [Pick(c.id, "full", c.tokens, 0.0, scores.rel[idx.pos[c.id]], i + 1, 0.0, 0.0, "everything is included (no budget applied)") for i, c in enumerate(ws.chunks)]
        return Selection("all", budget, picks, sum(c.tokens for c in ws.chunks), 0.0, 0.0, [], len(ws.chunks), "ignores the budget")
    pool = pool if pool is not None else build_pool(ws, scores, pool_size)
    if solver == "dp":
        state = exact(pool, budget, allow_skeleton)
        picks = [Pick(c.c.id, "skeleton" if s == 1 else "full", c.skel if s == 1 else c.full, round(_base(c, s), 4), c.rel, 0, round(_base(c, s), 4),
                      round(_base(c, s) / (c.skel if s == 1 else c.full), 5), "in the exact optimum for additive value") for c, s in zip(pool, state) if s]
        picks.sort(key=lambda p: -p.density)
    elif solver == "topk":
        state = topk(pool, budget)
        picks = [Pick(c.c.id, "full", c.full, round(c.v, 4), c.rel, 0, round(c.v, 4), round(c.v / c.full, 5), f"among the {sum(1 for x in state if x)} most relevant chunks that fit")
                 for c, s in sorted(zip(pool, state), key=lambda t: -t[0].rel) if s]
    else:
        state, picks = greedy(pool, budget, idx, allow_skeleton, synergy=solver == "synergy")
        if picks:
            single = max((k for k, c in enumerate(pool) if c.full <= budget), key=lambda k: pool[k].v, default=None)
            if single is not None and pool[single].v > objective(pool, state, idx) * 1.0001:
                state = [0] * len(pool)
                state[single] = 2
                c = pool[single]
                picks = [Pick(c.c.id, "full", c.full, round(c.v, 4), c.rel, 1, round(c.v, 4), round(c.v / c.full, 5), "one chunk beats everything the greedy pass assembled")]
    for i, p in enumerate(picks, 1):
        p.order = p.order or i
    used = sum(p.tokens for p in picks)
    sel_state = {p.id: p for p in picks}
    final_state = [(2 if sel_state[c.c.id].variant == "full" else 1) if c.c.id in sel_state else 0 for c in pool]
    return Selection(solver, budget, picks, used, objective(pool, final_state, idx), additive_value(pool, final_state), _excluded(ws, pool, scores, picks, budget, used, idx), len(pool))


def _excluded(ws, pool, scores, picks, budget, used, idx, limit: int = 30) -> list[dict]:
    chosen = {p.id: p for p in picks}
    left = budget - used
    cut = min((p.density for p in picks if p.density), default=0.0)
    out = []
    for k in sorted(range(len(pool)), key=lambda k: -pool[k].rel):
        c = pool[k]
        if c.c.id in chosen:
            continue
        sim_to = next((p for p in picks if ws.by_id[p.id].kind == c.c.kind and idx.similarity(c.i, idx.pos[p.id]) >= 0.8), None)
        if c.v <= 0:
            why = "not relevant to this task"
        elif sim_to is not None:
            why = f"redundant: near-duplicate of the chosen {ws.by_id[sim_to.id].name}"
        elif c.full > left and (c.skel is None or c.skel > left):
            why = f"did not fit: needs {c.full} tokens, {left} left"
        elif c.v / c.full < cut:
            why = f"lower value per token ({c.v / c.full:.4f}) than the cutoff ({cut:.4f})"
        else:
            why = "crowded out by chunks with a better marginal gain"
        out.append({"id": c.c.id, "name": c.c.name, "path": c.c.path, "rel": round(c.rel, 3), "tokens": c.full, "why": why})
        if len(out) >= limit:
            break
    return out
