# Knapsack: a context compiler that treats the context window as a budget

An agent that can see a repo, its docs, a pile of tool schemas and notes about the user cannot read all of it every time. The two
usual answers are to **dump everything** (cheap to build, expensive to run, and accuracy falls as the window fills with
irrelevant text) or to **take the top-k most similar chunks** (cheap, but blind to cost and to what a chunk needs in order to make sense).

**Knapsack is a compiler for the context window.** Give it a task and a token budget; it chooses exactly which chunks go in, at
which resolution, in which order, and tells you *why* each one is there and why each near miss is not.

```
 files · docs · notes · tool schemas
        │  chunk (AST for Python, headings for docs, one chunk per tool / per note), cost every chunk in tokens
        ▼
 rank   BM25 (0.55) + character-trigram TF-IDF "embedding stand-in" (0.30) + dependency-graph propagation (0.15)
        │  value = relevance⁴   (a chunk's probability of holding the evidence, not a similarity to be summed)
        ▼
 solve  multiple-choice knapsack: each chunk is  left out | outline | full text
        │  greedy by marginal gain per token, plus dependency completion and a redundancy penalty
        ▼
 pack   strongest chunks at the edges of the window (lost-in-the-middle aware); token count is exact, never over budget
        ▼
 context + manifest: every inclusion explained, every exclusion explained
```

## What makes it different

| Idea | What it does | Repo packers / naive RAG |
|---|---|---|
| **It is a budgeted optimisation, not a filter** | Chooses per chunk between *leave out*, a cheap *outline* (a signature, a tool's name and description, a heading and first sentence) and the *full text*, to maximise expected evidence under a hard token limit. | Packers include everything; RAG takes the top-k and ignores what each chunk costs. |
| **Dependencies are priced in** | A function is worth little without the settings it reads, and those settings are worth more once the function is in. The solver pulls them in together ("completes 2 chosen chunks that depend on it"). | Similarity search finds the function *or* the constant, rarely both. |
| **Redundancy is penalised** | A near-duplicate of something already chosen adds little, so the budget goes to different evidence. | Top-k happily fills the window with five copies of the same idea. |
| **Outlines as a first-class option** | A tool schema costs 160 tokens in full and 32 as an outline, and an outline is enough to *pick* the tool. | Chunks are all-or-nothing. |
| **Every decision is explained** | "relevance 0.66, 142 tokens: 0.0010 value per token; completes 2 chosen chunks" and, for what was left out, "did not fit: needs 411 tokens, 38 left" or "redundant: near-duplicate of the chosen get_session". | A ranked list. |
| **Context X-ray** | A treemap of the whole corpus, coloured by relevance, with the included chunks outlined and the evidence found or missed ringed green or red. | Nothing to look at. |
| **A/B against the baselines, in the box** | One click runs *dump everything* against *naive top-k* against Knapsack on an auto-generated question set, with an evidence measure that does not depend on any model, and a budget sweep. | Claims without a harness. |

## See it work (no API key needed)

On first start Knapsack generates a synthetic **"atlas" platform** (543 chunks, 62,747 tokens: 30-odd Python modules, their docs and runbooks, 48 tool
schemas, ADRs, a changelog, user notes) and 48 auto-generated questions with known evidence (settings, two-hop defaults, signatures, FAQs, "which tool would an
agent use to…", user notes). The question set shown in the app is the **held-out split (seed 11)**; the value exponent and the weights were tuned on a different one (seed 7).

Held-out results on seed 11 (re-measured on seeds 23, 31 and 42: Knapsack @ 2k holds 100% of the evidence on every set, top-k 88 to 92%):

| Strategy | Tokens per question | Evidence in context | Accuracy, distractible reader | Accuracy, strong reader | Cost per question |
|---|---:|---:|---:|---:|---:|
| Dump everything | 62,747 | 100% | 30% | 74% | $0.254 |
| Naive top-k @ 2k | 1,990 | 92% | 86% | 89% | $0.011 |
| **Knapsack @ 2k** | **1,991** | **100%** | **93%** | **96%** | **$0.011** |
| Naive top-k @ 8k | 7,552 | 100% | 79% | 90% | $0.033 |
| Knapsack @ 8k | 7,562 | 100% | 79% | 90% | $0.033 |

The budget sweep (seed 11, distractible reader, evidence in context):

| Budget (tokens) | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 | 32,000 | 64,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive top-k | 88% | 92% | 98% | 100% | 100% | 100% | 100% |
| Greedy by density | 88% | 92% | 100% | 100% | 100% | 100% | 100% |
| **Knapsack** | **94%** | **100%** | 100% | 100% | 100% | 100% | 100% |

### What those numbers do and do not say

* **The headline is a budget of about 2k tokens, not 8k.** At 8k the question set is easy: top-k and Knapsack both find every piece of evidence and tie. The
  planned "8k beats a 64k dump" is true (same evidence, 7.5k vs 63k tokens, 8x cheaper, and higher accuracy for a distractible reader), but it is
  top-k that does that too. What Knapsack adds is at **1k to 4k tokens**: at 2k it holds 100% of the evidence against 92% for top-k, at 31x lower cost than dumping.
* **At 500 tokens it is a wash.** On seed 11 Knapsack is slightly *behind* top-k (77% vs 79% evidence); on the tuning set and the other three held-out sets it is ahead by 4 to 14 points. A budget that small cannot hold an
  answer plus what it depends on, and neither strategy can fix that.
* **The accuracy columns come from two *simulated* readers**, not from a model. They are documented functions (window size, dilution by irrelevant tokens, "lost in the middle")
  and every number they produce is a function of the context handed to them. The only model-free number is **evidence in context**; trust that one. The optional
  *Claude A/B* tab runs the same comparison against a real model (billed: the dump arm sends the whole corpus per question); it is **not run in the test-suite and no figure above comes from it**.
* **The demo workspace is synthetic and was written by the same author as the question generator.** It is a controlled benchmark, not evidence about your repo. Check your repo (below).
* **Token counts are an estimate** (a regex that mimics BPE: words, long words split every ~7 letters, digit groups of 3, one per punctuation mark and newline). It is additive, so a budget is exact *in estimated tokens*; real
  tokenisers will differ by some percent, so leave a margin if you pass this to a hard limit.

### On real repositories (the honest part)

Run on the author's own earlier projects (`--folder ..\Tollgate-MCP-Access-Broker`, 243 chunks, 93k tokens; `..\Mnemos-Agent-Memory-Layer`, 78k tokens), with the auto-generated questions
(only 14 each: constants, signatures), evidence in context:

| | 1k | 2k | 4k |
|---|---:|---:|---:|
| Tollgate: top-k / Knapsack | 50% / 57% | **86% / 57%** | 93% / 100% |
| Mnemos: top-k / Knapsack | 64% / 57% | 71% / 64% | 79% / 79% |

So **on small real repos Knapsack is not reliably better than top-k at tight budgets, and at 2k it is clearly worse on Tollgate.** The cause, from looking at the misses: real "head" chunks (all the settings of a module) and
`main()`-style functions cost 600 to 1,300 tokens, half or more of a 2k budget, and the knapsack spends the budget on many small, individually plausible chunks instead of the one big chunk
that holds the answer. It wins at 4k, where the big chunk fits. This is a limitation of the chunking (modules are split by top-level definition, not by what a question needs) and of 14 questions (one question is 7 points), and I did not tune it away: the ranker
and exponent were fitted on the synthetic corpus, and fitting them to these two repos would be fitting to the test. If you use it on a real repo, run `python -m knapsack --folder <repo> bench --budget 4000` first.

## Run it

```powershell
start.bat                        # creates .venv, installs, opens http://127.0.0.1:8140
# or
python -m venv .venv ; .venv\Scripts\pip install -r requirements.txt ; .venv\Scripts\python run.py
```

The dashboard has four tabs: **Context X-ray** (pick a benchmark question or type your own task, drag the budget, switch solver, ordering and outlines, click any tile for the chunk, its signals and dependencies),
**A/B benchmark** (verdict, strategy table, per-question grid, budget sweep, optional Claude A/B), **Corpus** (what was indexed, and a form to index your own folder) and **How it works**.

Command line and library:

```powershell
python -m knapsack corpus                                              # what was indexed
python -m knapsack compile "How do retries work in the auth module?" --budget 3000 --show
python -m knapsack bench --budget 2000                                 # dump vs top-k vs Knapsack on the held-out questions
python -m knapsack --folder C:\path\to\your\repo bench --budget 4000   # same, on your own folder
python examples\compile_a_context.py                                   # the library in 30 lines
```

```python
from knapsack import Workspace, compile_context
ws = Workspace.from_folder("my-repo")
r = compile_context(ws, "What is the default timeout of fetch_report()?", budget=4000)
r["tokens"]            # <= 4000, guaranteed (in estimated tokens)
r["context"]           # paste this into the prompt
r["manifest"]          # [{id, variant, tokens, relevance, why}, ...]
r["excluded"]          # what was left out, and why
```

| HTTP | |
|---|---|
| `GET /api/meta` `/api/corpus` `/api/questions` `/api/chunk/{id}` | what is indexed, the question set, one chunk with dependencies |
| `POST /api/compile` | `{task or question_id, budget, solver, order, allow_skeleton}` → selection, packed context, per-signal scores, evidence groups, simulated readings |
| `POST /api/ab` `GET /api/sweep` | the three-way comparison at a budget; the sweep over budgets |
| `POST /api/ab_claude` | the same A/B against a real model (needs `ANTHROPIC_API_KEY`; billed) |
| `POST /api/workspace` | index another folder, or `{"folder": "demo"}` to switch back |

Solvers: `synergy` (Knapsack, default), `dp` (exact dynamic programme on additive value, the upper bound for additive models), `density`, `topk`, `all`.
Orders: `edges` (strongest chunks first and last), `relevance`, `file`. Use `KNAPSACK_PORT`, `KNAPSACK_FOLDER`, `KNAPSACK_DISABLE_CLAUDE=1` to configure (see `.env.example`).

## Tests

```powershell
.venv\Scripts\python -m pytest -q        # 94 tests, ~16 s, no network, no API key
```

They check, among other things: the token estimator is additive; chunkers on Python, Markdown, JSON tool lists and JSONL notes; every solver stays within every budget; the DP equals a brute-force optimum on small
instances; Knapsack completes two-hop questions; outlines are chosen for tools; the simulated readers behave as documented (truncation beyond the window, dilution, lost in the middle); every generated answer is really in its evidence chunk; the
A/B headline (cost, accuracy, evidence) on held-out questions; the Claude path against a fake client (beta fallbacks for opus, plain calls otherwise, error mapping); the API, folder ingest, and a regression test for a cache bug found while writing this README (see below).

## Limitations

* Chunk granularity is the main lever and the main weakness: one chunk per top-level Python definition or Markdown section is a good default for the demo and a mediocre one for modules with huge `head` blocks.
* "Embeddings" are character-trigram TF-IDF and a 64-d hashed vector, chosen so it runs offline. A learned embedding model would rank better; the solver does not care where the scores come from (`rank.Index.score`).
* Dependency edges come from Python names (imports, defaults, constants) and from docs that mention identifiers; JS/TS files are chunked as text with no edges.
* Auto-generated questions are a proxy for real tasks. They test "is the evidence in the context", not "will the model reason well with it".
* A bug found late: A/B and sweep results were cached on the workspace keyed by budget only, so two question sets on one workspace silently shared results. It is fixed (cache keyed by the question set) and covered by a regression test, and the tables above were re-measured after the fix.
