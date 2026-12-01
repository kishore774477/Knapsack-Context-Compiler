import itertools

import pytest

from knapsack import compile_context
from knapsack.pack import ORDERS, pack
from knapsack.rank import index_for
from knapsack.solve import SOLVERS, Cand, build_pool, exact, solve


def _cand(i, full, skel, v, sf=0.3):
    return Cand(i, None, v, v, full, skel, sf)


# ---------------------------------------------------------------------------- ranking
def test_ranking_finds_the_chunk_a_question_is_about(ws, questions):
    idx = index_for(ws)
    hits = 0
    const_qs = [q for q in questions if q.type in ("const", "signature", "faq")]
    for q in const_qs:
        sc = idx.score(q.text)
        top = sorted(range(idx.n), key=lambda i: -sc.rel[i])[:5]
        gold = {i for g in q.needs for i in g["any_of"]}
        hits += any(ws.chunks[i].id in gold for i in top)
    assert hits / len(const_qs) >= 0.8


def test_scores_are_normalised_and_value_is_sharply_peaked(ws):
    sc = index_for(ws).score("What is the default timeout of get_session() in the sessions module?")
    assert max(sc.rel) <= 1.0 + 1e-9 and min(sc.rel) >= 0.0
    best = max(range(len(sc.rel)), key=lambda i: sc.rel[i])
    assert sc.value(best) > 20 * sc.value(sorted(range(len(sc.rel)), key=lambda i: -sc.rel[i])[20])      # rel**4 separates the winner from the pack
    assert sc.value(min(range(len(sc.rel)), key=lambda i: sc.rel[i])) == 0.0


# ---------------------------------------------------------------------------- the budget is a hard limit
@pytest.mark.parametrize("solver", ["synergy", "dp", "density", "topk"])
@pytest.mark.parametrize("budget", [300, 1000, 2000, 6000, 20000])
def test_every_solver_respects_the_budget(ws, bench, questions, solver, budget):
    for q in questions[:6]:
        sel, packed = bench.compile(q.text, solver, budget)
        assert sel.used <= budget
        assert packed.tokens <= budget
        assert len({p.id for p in sel.picks}) == len(sel.picks)           # no chunk twice


def test_packed_token_count_matches_the_estimator(ws, bench, questions):
    from knapsack.tokens import estimate_tokens

    _, packed = bench.compile(questions[0].text, "synergy", 4000)
    assert packed.tokens == estimate_tokens(packed.text)


def test_dump_everything_ignores_the_budget(ws, bench):
    sel, packed = bench.compile("anything", "all", 100)
    assert packed.tokens == ws.total_tokens and len(sel.picks) == len(ws.chunks)


def test_unknown_solver_and_order_are_rejected(ws, bench):
    with pytest.raises(ValueError):
        solve(ws, index_for(ws).score("x"), 1000, "magic")
    sel, _ = bench.compile("timeout", "synergy", 1000)
    with pytest.raises(ValueError):
        pack(ws, sel, "sideways")


# ---------------------------------------------------------------------------- exact knapsack
def test_dp_matches_brute_force_on_small_instances():
    items = [_cand(0, 10, 4, 5.0), _cand(1, 6, 2, 3.0), _cand(2, 8, None, 4.5), _cand(3, 3, 1, 1.2), _cand(4, 12, 5, 6.0, sf=0.5)]
    for budget in (5, 9, 14, 20, 28):
        best = 0.0
        for state in itertools.product((0, 1, 2), repeat=len(items)):
            cost = val = 0.0
            ok = True
            for c, s in zip(items, state):
                if s == 1 and c.skel is None:
                    ok = False
                    break
                cost += c.full if s == 2 else c.skel if s == 1 else 0
                val += 0 if s == 0 else c.v * (c.sf if s == 1 else 1.0)
            if ok and cost <= budget:
                best = max(best, val)
        state = exact(items, budget)
        got = sum(0 if s == 0 else c.v * (c.sf if s == 1 else 1.0) for c, s in zip(items, state))
        used = sum(c.full if s == 2 else c.skel if s == 1 else 0 for c, s in zip(items, state))
        assert used <= budget
        assert got == pytest.approx(best, rel=1e-9)         # quantum is 1 token here, so the DP is exact


def test_dp_value_is_at_least_the_greedy_value_on_the_additive_objective(ws, bench, questions):
    for q in questions[:8]:
        d = bench.compile(q.text, "dp", 2000)[0]
        g = bench.compile(q.text, "density", 2000)[0]
        assert d.additive >= g.additive - 0.02 * max(d.additive, 1e-9)          # DP quantises costs, so allow a hair


# ---------------------------------------------------------------------------- what the knapsack adds
def test_synergy_pulls_in_the_settings_a_function_reads(ws, bench, questions):
    mh = [q for q in questions if q.type == "multihop"]
    assert mh
    both = 0
    for q in mh:
        sel, packed = bench.compile(q.text, "synergy", 3000)
        have = {it["id"] for it in packed.items if it["variant"] == "full"}
        both += all(any(i in have for i in g["any_of"]) for g in q.needs)
    assert both / len(mh) >= 0.75


def test_picks_explain_themselves(bench, questions):
    sel, _ = bench.compile(questions[0].text, "synergy", 2000)
    assert sel.picks
    assert all(p.why and p.tokens > 0 and p.order >= 1 for p in sel.picks)
    assert {e["why"] for e in sel.excluded}                    # something was left out, with a reason
    assert all(e["why"] for e in sel.excluded)


def test_tools_are_offered_as_outlines_when_the_full_schema_is_too_dear(ws, bench):
    tool_qs = [q for q in bench.questions if q.type == "tool"]
    assert tool_qs
    seen_outline = False
    for q in tool_qs:
        sel, _ = bench.compile(q.text, "synergy", 1000)
        seen_outline |= any(p.variant == "skeleton" for p in sel.picks)
    assert seen_outline


def test_turning_outlines_off_means_only_full_chunks(bench, questions):
    sel, _ = bench.compile(questions[0].text, "synergy", 2000, allow_skeleton=False)
    assert all(p.variant == "full" for p in sel.picks)


def test_redundant_near_duplicates_do_not_both_get_in(ws, bench):
    sel, _ = bench.compile("What is the default timeout of get_session() in the sessions module?", "synergy", 600)
    names = [p.id for p in sel.picks]
    assert len(names) == len(set(names))
    assert sel.used <= 600


def test_a_single_huge_chunk_cannot_blow_the_budget(ws, bench):
    biggest = max(ws.chunks, key=lambda c: c.tokens)
    sel, _ = bench.compile(biggest.name + " " + biggest.path, "synergy", biggest.tokens // 2)
    assert all(p.tokens <= biggest.tokens // 2 for p in sel.picks)


def test_pool_adds_dependencies_of_candidates(ws, bench, questions):
    pool = build_pool(ws, bench.scores(questions[0].text))
    ids = {c.c.id for c in pool}
    for c in pool:
        for d, w in c.deps:
            assert pool[d].c.id in ids and w >= 0.5


# ---------------------------------------------------------------------------- ordering
@pytest.mark.parametrize("order", ORDERS)
def test_every_order_keeps_the_same_chunks(bench, questions, order):
    sel, _ = bench.compile(questions[1].text, "synergy", 3000)
    packed = pack(bench.ws, sel, order)
    assert {it["id"] for it in packed.items} == {p.id for p in sel.picks}
    ends = [it["end"] for it in packed.items]
    assert ends == sorted(ends) and packed.items[0]["start"] == 0
    assert packed.items[-1]["end"] == packed.tokens


def test_edges_order_puts_the_strongest_chunks_first_and_last(bench, questions):
    sel, _ = bench.compile(questions[1].text, "synergy", 6000)
    rels = [it["rel"] for it in pack(bench.ws, sel, "edges").items]
    assert len(rels) >= 6
    mid = rels[len(rels) // 2 - 1: len(rels) // 2 + 2]
    assert max(rels[0], rels[-1]) >= max(mid)
    assert min(mid) <= min(rels[0], rels[-1])


# ---------------------------------------------------------------------------- public helper
def test_compile_context_end_to_end(ws):
    r = compile_context(ws, "What is the default timeout of get_session() in the sessions module?", budget=1500)
    assert r["tokens"] <= 1500 and r["dump_tokens"] == ws.total_tokens
    for m in r["manifest"]:
        assert ws.by_id[m["id"]].render(m["variant"]) in r["context"]      # every manifest entry is really in the text
    assert all(m["why"] for m in r["manifest"])
    assert any("sessions" in m["id"] for m in r["manifest"])
    assert r["tokens"] < r["dump_tokens"] / 20


def test_solvers_listed():
    assert set(SOLVERS) == {"synergy", "dp", "density", "topk", "all"}
