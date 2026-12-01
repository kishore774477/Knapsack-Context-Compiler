"""Relevance: how much does each chunk matter for this task? Three signals, all measured, none assumed.

* **BM25** over identifier-aware terms (``MAX_RETRIES`` also matches "max retries"); the path and name are indexed too.
* **Character n-gram TF-IDF vectors**: a local stand-in for an embedding model (catches "retry"/"retries", "notifier"/"notification").
* **Dependency graph**: the strongest direct hits pass part of their score to the chunks they depend on (a function to the
  settings it reads), so a multi-hop question finds its second hop.

They are fused into one relevance in [0, 1]. The *value* a knapsack maximises is ``relevance ** 4``: a stand-in for the
probability that the chunk holds the evidence. The exponent is sharp on purpose: evidence is concentrated in one or two chunks,
so ten mediocre chunks must not outweigh the one that has the answer (with a gentler exponent they did, and a tight budget was
spent on cheap, irrelevant filler). It was chosen on a development split of questions and reported on a held-out one.
"""
from __future__ import annotations

import math
import zlib
from collections import Counter
from dataclasses import dataclass

from .corpus import Workspace
from .tokens import analyze

K1, B = 1.2, 0.75
WEIGHTS = (0.55, 0.30, 0.15)
VALUE_GAMMA = 4.0
DENSE = 64


@dataclass
class Scores:
    rel: list
    bm25: list
    emb: list
    graph: list
    query_terms: list

    def value(self, i: int) -> float:
        return self.rel[i] ** VALUE_GAMMA if self.rel[i] >= 0.04 else 0.0


def _grams(term: str) -> list[str]:
    s = f"^{term}$"
    return [s[i:i + 3] for i in range(max(1, len(s) - 2))]


class Index:
    def __init__(self, ws: Workspace):
        self.ws = ws
        chunks = ws.chunks
        self.n = len(chunks)
        self.pos = {c.id: i for i, c in enumerate(chunks)}
        tfs = [Counter(analyze(f"{c.path} {c.name} {c.name} {c.text}")) for c in chunks]
        self.len = [sum(tf.values()) for tf in tfs]
        self.avg = sum(self.len) / max(self.n, 1)
        df: Counter = Counter()
        for tf in tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (self.n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.inv: dict[str, list] = {}
        for i, tf in enumerate(tfs):
            for t, f in tf.items():
                self.inv.setdefault(t, []).append((i, f))
        gdf: Counter = Counter()
        gtfs = []
        for tf in tfs:
            g: Counter = Counter()
            for t, f in tf.items():
                for gr in _grams(t):
                    g[gr] += f
            gtfs.append(g)
            gdf.update(g.keys())
        self.gidf = {g: math.log(1 + self.n / d) for g, d in gdf.items()}
        self.ginv: dict[str, list] = {}
        self.dense: list[list[float]] = []
        for i, g in enumerate(gtfs):
            w = {k: (1 + math.log(v)) * self.gidf[k] for k, v in g.items()}
            norm = math.sqrt(sum(x * x for x in w.values())) or 1.0
            for k, x in w.items():
                self.ginv.setdefault(k, []).append((i, x / norm))
            vec = [0.0] * DENSE
            for t, f in tfs[i].items():
                h = zlib.crc32(t.encode())
                vec[h % DENSE] += (1 + math.log(f)) * self.idf[t] * (1 if (h >> 16) & 1 else -1)
            nv = math.sqrt(sum(x * x for x in vec)) or 1.0
            self.dense.append([x / nv for x in vec])
        self.deps = [[(self.pos[d], w) for d, w in c.deps if d in self.pos] for c in chunks]
        self._sim: dict = {}

    def similarity(self, i: int, j: int) -> float:
        key = (i, j) if i < j else (j, i)
        v = self._sim.get(key)
        if v is None:
            v = self._sim[key] = sum(a * b for a, b in zip(self.dense[i], self.dense[j]))
        return v

    def score(self, task: str, weights=WEIGHTS) -> Scores:
        q = analyze(task)
        bm = [0.0] * self.n
        for t in set(q):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.inv[t]:
                bm[i] += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * self.len[i] / self.avg))
        qg: Counter = Counter()
        for t in q:
            for gr in _grams(t):
                qg[gr] += 1
        qw = {k: (1 + math.log(v)) * self.gidf.get(k, 0.0) for k, v in qg.items()}
        qn = math.sqrt(sum(x * x for x in qw.values())) or 1.0
        em = [0.0] * self.n
        for k, x in qw.items():
            for i, w in self.ginv.get(k, ()):
                em[i] += (x / qn) * w
        bmax, emax = max(bm) or 1.0, max(em) or 1.0
        bm = [x / bmax for x in bm]
        em = [x / emax for x in em]
        seed = [0.6 * a + 0.4 * b for a, b in zip(bm, em)]
        graph = [0.0] * self.n
        for s in sorted(range(self.n), key=lambda i: -seed[i])[:12]:
            for d, w in self.deps[s]:
                graph[d] = max(graph[d], seed[s] * w * 0.7)
        rel = [min(1.0, weights[0] * a + weights[1] * b + weights[2] * g) for a, b, g in zip(bm, em, graph)]
        return Scores(rel, bm, em, graph, q)


def index_for(ws: Workspace) -> Index:
    if ws.index is None:
        ws.index = Index(ws)
    return ws.index
