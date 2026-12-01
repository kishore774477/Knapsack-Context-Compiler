"""Command line: python -m knapsack <command>"""
from __future__ import annotations

import argparse
import sys

from . import compile_context
from .bench import Benchmark, generate_questions
from .server import BENCH_SEED, load_workspace
from .solve import SOLVERS


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="knapsack", description="Choose exactly what goes into a token budget")
    ap.add_argument("--folder", help="index this folder instead of the built-in demo workspace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("corpus", help="what was indexed")
    p = sub.add_parser("compile", help="compile a context for a task")
    p.add_argument("task"); p.add_argument("--budget", type=int, default=4000); p.add_argument("--solver", default="synergy", choices=SOLVERS); p.add_argument("--show", action="store_true", help="print the context")
    p = sub.add_parser("bench", help="A/B against dumping everything and naive top-k")
    p.add_argument("--budget", type=int, default=8000)
    a = ap.parse_args(argv)
    ws = load_workspace(a.folder)
    if a.cmd == "corpus":
        s = ws.summary()
        print(f"{s['name']}: {s['chunks']} chunks, {s['tokens']:,} tokens, {s['edges']} dependency edges, {s['outlines']} chunks have an outline")
        for k, v in s["kinds"].items():
            print(f"  {k:<7} {v['chunks']:>4} chunks {v['tokens']:>7,} tokens")
        for f in s["files"][:8]:
            print(f"  {f['tokens']:>6,}  {f['path']}")
    elif a.cmd == "compile":
        r = compile_context(ws, a.task, a.budget, a.solver)
        print(f"{r['tokens']:,} of {r['budget']:,} tokens ({r['tokens'] / r['dump_tokens']:.1%} of the {r['dump_tokens']:,} in the corpus), {len(r['manifest'])} chunks\n")
        for m in r["manifest"]:
            print(f"  {m['tokens']:>5}  {m['variant']:<8} {m['id']}\n           {m['why']}")
        if a.show:
            print("\n" + r["context"])
    elif a.cmd == "bench":
        qs = generate_questions(ws, seed=BENCH_SEED)
        if not qs:
            sys.exit("could not generate questions from this folder (it needs code with constants, docs, tools or notes)")
        r = Benchmark(ws, qs).ab(a.budget)
        print(f"{r['n']} auto-generated questions, held-out split; reader profiles are simulated (see README)\n")
        print(f"{'strategy':<24}{'tokens':>8}{'evidence':>10}{'acc (distractible)':>20}{'acc (focused)':>15}{'$/question':>12}")
        for s in r["strategies"]:
            print(f"{s['label']:<24}{s['tokens']:>8,}{s['in_context']:>10.0%}{s['accuracy']['sim-distractible']:>20.0%}{s['accuracy']['sim-focused']:>15.0%}{s['cost']['sim-focused']:>12.4f}")


if __name__ == "__main__":
    main()
