"""Compile a context for one task, see why each chunk is in, and compare with dumping everything.

    python examples/compile_a_context.py                      # the built-in synthetic workspace
    python examples/compile_a_context.py path/to/your/repo "how does retry work?" 3000
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knapsack import Workspace, compile_context          # noqa: E402
from knapsack.server import load_workspace               # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else None
task = sys.argv[2] if len(sys.argv) > 2 else "What is the default timeout of get_session() in the sessions module?"
budget = int(sys.argv[3]) if len(sys.argv) > 3 else 2000

ws = load_workspace(folder) if folder else load_workspace(None)
result = compile_context(ws, task, budget=budget)

print(f"task:    {task}")
print(f"context: {result['tokens']:,} of {budget:,} tokens  (the whole corpus is {result['dump_tokens']:,}, "
      f"so {result['dump_tokens'] / max(result['tokens'], 1):.0f}x smaller)\n")
for m in result["manifest"]:
    print(f"  {m['tokens']:>4} tok  {m['variant']:<8} {m['id']}\n             {m['why']}")
print("\nleft out, with reasons:")
for e in result["excluded"][:5]:
    print(f"  {e['id']}  ({e['why']})")
print("\n--- first 600 characters of the context you would send ---")
print(result["context"][:600])
