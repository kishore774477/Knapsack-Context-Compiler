"""FastAPI app: the compiler API and the dashboard."""
from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .bench import SWEEP_BUDGETS, Benchmark, generate_questions
from .corpus import Workspace
from .generate import generate
from .pack import ORDERS, pack
from .reader import PROFILES, ClaudeReader, claude_available, claude_models, read
from .solve import SOLVERS

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("KNAPSACK_DATA", ROOT / "data"))
BENCH_SEED = 11          # the questions shown here were NOT used to tune the ranker or the value exponent (those used seed 7)
PRESETS = [500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000, 48000, 64000]
SOLVER_INFO = {"synergy": "Knapsack: greedy by marginal gain, with dependencies and redundancy", "dp": "Exact DP on additive value", "density": "Greedy by value per token",
               "topk": "Naive top-k by relevance", "all": "Dump everything (ignores the budget)"}


class CompileReq(BaseModel):
    task: str | None = None
    question_id: str | None = None
    budget: int = 8000
    solver: str = "synergy"
    allow_skeleton: bool = True
    order: str = "edges"
    include_scores: bool = True


class ABReq(BaseModel):
    budget: int = 8000
    order: str = "edges"
    n: int | None = None


class ClaudeABReq(BaseModel):
    model: str
    budget: int = 8000
    n: int = 8


class WorkspaceReq(BaseModel):
    folder: str | None = None


def load_workspace(folder: str | None) -> Workspace:
    if folder and folder != "demo":
        return Workspace.from_folder(folder)
    target = DATA / "workspace"
    if not (target / "src" / "config.py").exists():
        generate(target)
    return Workspace.from_folder(target, name="atlas-demo (synthetic)")


def create_app(folder: str | None = None, precompute: bool = True) -> FastAPI:
    state: dict = {}

    def install(ws: Workspace) -> None:
        state["ws"], state["bench"] = ws, Benchmark(ws, generate_questions(ws, seed=BENCH_SEED))
        state["sweeping"] = False
        if precompute:
            def work(b=state["bench"]):
                state["sweeping"] = True
                try:
                    b.sweep(solvers=("topk", "density", "synergy"))
                    b.ab(2000)
                finally:
                    state["sweeping"] = False
            threading.Thread(target=work, daemon=True).start()

    install(load_workspace(folder or os.getenv("KNAPSACK_FOLDER")))

    app = FastAPI(title="Knapsack", version=__version__, description="A context compiler: which chunks of a corpus go into a token budget, and why.")
    app.state.get = lambda: state

    def bench() -> Benchmark:
        return state["bench"]

    def need_solver(solver: str, order: str) -> None:
        if solver not in SOLVERS:
            raise HTTPException(400, f"unknown solver '{solver}' (choose from {', '.join(SOLVERS)})")
        if order not in ORDERS:
            raise HTTPException(400, f"unknown order '{order}' (choose from {', '.join(ORDERS)})")

    @app.get("/api/meta")
    def meta():
        ws = state["ws"]
        s = ws.summary()
        s["files"] = s["files"][:40]
        return {"version": __version__, "workspace": s, "solvers": [{"name": k, "title": SOLVER_INFO[k]} for k in SOLVERS], "orders": list(ORDERS), "presets": PRESETS,
                "readers": [{"name": p.name, "title": p.title, "window": p.window} for p in PROFILES.values()],
                "claude": [{"name": m} for m in claude_models()] if claude_available() else [], "sweep_budgets": SWEEP_BUDGETS, "bench_seed": BENCH_SEED}

    @app.get("/api/corpus")
    def corpus():
        ws = state["ws"]
        return {"chunks": [c.light() for c in ws.chunks], "summary": ws.summary()}

    @app.get("/api/questions")
    def questions():
        return [q.to_dict() for q in bench().questions]

    @app.get("/api/chunk/{cid:path}")
    def chunk(cid: str):
        ws = state["ws"]
        c = ws.by_id.get(cid)
        if c is None:
            raise HTTPException(404, f"no such chunk {cid}")
        used_by = [{"id": o.id, "name": o.name} for o in ws.chunks if any(d == c.id for d, _ in o.deps)]
        return {**c.light(), "text": c.text, "skeleton": c.skeleton, "line": c.line, "deps": [{"id": d, "name": ws.by_id[d].name, "weight": w} for d, w in c.deps],
                "used_by": used_by[:20]}

    @app.post("/api/compile")
    def compile_(req: CompileReq):
        need_solver(req.solver, req.order)
        if not 100 <= req.budget <= 1_000_000:
            raise HTTPException(400, "budget must be between 100 and 1,000,000 tokens")
        b = bench()
        q = b.by_id.get(req.question_id) if req.question_id else None
        if req.question_id and q is None:
            raise HTTPException(404, f"no such question {req.question_id}")
        task = q.text if q else (req.task or "").strip()
        if not task:
            raise HTTPException(400, "give a task or a question_id")
        sel, packed = b.compile(task, req.solver, req.budget, req.allow_skeleton, req.order)
        ws = state["ws"]
        out = {"task": task, "question": q.to_dict() if q else None, "budget": req.budget, "solver": req.solver, "order": packed.order,
               "selection": sel.to_dict(), "packed": packed.to_dict(), "dump_tokens": ws.total_tokens,
               "cost": {"selected": (packed.tokens + 30) * 4 / 1e6, "dump": (ws.total_tokens + 30) * 4 / 1e6}}
        if req.include_scores:
            sc = b.scores(task)
            idx = b.idx
            out["scores"] = {c.id: [round(sc.rel[i], 3), round(sc.bm25[i], 3), round(sc.emb[i], 3), round(sc.graph[i], 3)] for i, c in enumerate(ws.chunks) if sc.rel[i] > 0.001}
        if q:
            present = {(it["id"], it["variant"]) for it in packed.items}
            out["groups"] = [{"level": g["level"], "chunks": [{"id": i, "name": ws.by_id[i].name, "path": ws.by_id[i].path} for i in g["any_of"]],
                              "satisfied": any((i, "full") in present or (g["level"] == "skeleton" and (i, "skeleton") in present) for i in g["any_of"])} for g in q.needs]
            out["reading"] = {name: read(p, packed, q) for name, p in PROFILES.items()}
        return out

    @app.post("/api/ab")
    def ab(req: ABReq):
        if req.order not in ORDERS:
            raise HTTPException(400, "unknown order")
        if not 200 <= req.budget <= 200_000:
            raise HTTPException(400, "budget must be between 200 and 200,000 tokens")
        return {**bench().ab(req.budget, req.order, req.n), "questions": {q.id: {"type": q.type, "text": q.text} for q in bench().questions}}

    @app.get("/api/sweep")
    def sweep():
        return {**bench().sweep(solvers=("topk", "density", "synergy")), "computing": state.get("sweeping", False)}

    @app.post("/api/ab_claude")
    def ab_claude(req: ClaudeABReq):
        if not claude_available() or req.model not in claude_models():
            raise HTTPException(400, f"model '{req.model}' is not available (set ANTHROPIC_API_KEY)")
        if not 1 <= req.n <= 20:
            raise HTTPException(400, "n must be between 1 and 20")
        try:
            return bench().ab_claude(ClaudeReader(req.model), req.budget, req.n)
        except RuntimeError as e:
            raise HTTPException(502, str(e))

    @app.post("/api/workspace")
    def workspace(req: WorkspaceReq):
        try:
            ws = load_workspace(req.folder)
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))
        if not ws.chunks:
            raise HTTPException(400, "no readable files found in that folder")
        install(ws)
        return {"workspace": ws.summary(), "questions": len(state["bench"].questions)}

    @app.get("/")
    def index():
        return FileResponse(ROOT / "web" / "index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    return app
