import json
import types

import anthropic
import httpx
import pytest

from knapsack import reader as R
from knapsack.bench import Question, generate_questions
from knapsack.pack import Packed
from knapsack.reader import PROFILES, ClaudeReader, claude_available, normalise, read


def _packed(*specs):
    """specs: (id, variant, tokens) -> a Packed with consecutive positions."""
    items, pos = [], 0
    for i, v, t in specs:
        items.append({"id": i, "variant": v, "tokens": t, "start": pos, "end": pos + t, "rel": 0.5})
        pos += t
    return Packed(items, pos, "", "edges")


Q = Question("q1", "const", "What is X?", "42", [{"any_of": ["gold"], "level": "full"}])
FOCUS, DIST = PROFILES["sim-focused"], PROFILES["sim-distractible"]


# ---------------------------------------------------------------------------- simulated readers
def test_no_evidence_means_a_guess():
    r = read(FOCUS, _packed(("other", "full", 500)), Q)
    assert r["p"] == FOCUS.guess and not r["in_context"] and not r["in_window"]


def test_evidence_in_a_short_context_is_read_reliably():
    r = read(FOCUS, _packed(("gold", "full", 400)), Q)
    assert r["in_context"] and r["p"] == pytest.approx(FOCUS.base, abs=0.01)


def test_an_outline_does_not_satisfy_a_full_text_group_but_does_a_skeleton_group():
    assert not read(FOCUS, _packed(("gold", "skeleton", 50)), Q)["in_context"]
    tq = Question("q2", "tool", "Which tool?", "x", [{"any_of": ["gold"], "level": "skeleton"}])
    assert read(FOCUS, _packed(("gold", "skeleton", 50)), tq)["in_context"]


def test_every_evidence_group_is_needed():
    q = Question("q3", "multihop", "?", "1", [{"any_of": ["a"], "level": "full"}, {"any_of": ["b", "c"], "level": "full"}])
    assert not read(FOCUS, _packed(("a", "full", 100)), q)["in_context"]
    assert read(FOCUS, _packed(("a", "full", 100), ("c", "full", 100)), q)["in_context"]


def test_dilution_lowers_accuracy_as_irrelevant_tokens_grow():
    small = read(DIST, _packed(("gold", "full", 300), ("n", "full", 1500)), Q)["p"]
    big = read(DIST, _packed(("gold", "full", 300), ("n", "full", 20000)), Q)["p"]
    assert big < small - 0.1
    assert read(DIST, _packed(("gold", "full", 300), ("n", "full", 1500)), Q)["dilution"] == 0.0     # under 2k irrelevant tokens: no penalty


def test_dilution_is_capped():
    r = read(DIST, _packed(("gold", "full", 300), ("n", "full", 31000)), Q)
    assert r["dilution"] <= 0.5


def test_evidence_beyond_the_window_is_lost():
    r = read(DIST, _packed(("n", "full", 33000), ("gold", "full", 300)), Q)
    assert r["in_context"] and not r["in_window"] and r["p"] == DIST.guess        # packed, but the model never sees it
    assert read(FOCUS, _packed(("n", "full", 33000), ("gold", "full", 300)), Q)["in_window"]


def test_lost_in_the_middle():
    filler = 8000
    start = read(DIST, _packed(("gold", "full", 300), ("n", "full", filler)), Q)["p"]
    middle = read(DIST, _packed(("n", "full", filler // 2), ("gold", "full", 300), ("n2", "full", filler // 2)), Q)["p"]
    end = read(DIST, _packed(("n", "full", filler), ("gold", "full", 300)), Q)["p"]
    assert middle < start and middle < end


def test_a_distractible_reader_gains_more_from_a_small_context():
    small = _packed(("gold", "full", 300), ("n", "full", 1000))
    dump = _packed(("n", "full", 12000), ("gold", "full", 300), ("n2", "full", 12000))
    gap_dist = read(DIST, small, Q)["p"] - read(DIST, dump, Q)["p"]
    gap_focus = read(FOCUS, small, Q)["p"] - read(FOCUS, dump, Q)["p"]
    assert gap_dist > gap_focus > 0


def test_cost_grows_with_tokens():
    assert read(FOCUS, _packed(("gold", "full", 300)), Q)["cost"] < read(FOCUS, _packed(("gold", "full", 30000)), Q)["cost"]


# ---------------------------------------------------------------------------- question generation
def test_questions_cover_the_types_and_are_stable(ws):
    a, b = generate_questions(ws, seed=11), generate_questions(ws, seed=11)
    assert [q.text for q in a] == [q.text for q in b]
    assert {q.type for q in a} == {"const", "multihop", "signature", "faq", "tool", "memory"}
    assert len(a) == 48 and len({q.id for q in a}) == 48
    assert [q.text for q in generate_questions(ws, seed=7)] != [q.text for q in a]      # dev split differs from the held-out split
    assert len(generate_questions(ws, n=5, seed=11)) == 5


def test_every_answer_really_is_in_its_evidence(ws, questions):
    for q in questions:
        texts = [" ".join(ws.by_id[i].text for i in g["any_of"]) for g in q.needs]
        blob = " ".join(texts)
        if q.type in ("const", "multihop"):
            assert str(q.answer).strip("'\"") in blob or str(q.answer) in blob, q.text
        elif q.type == "signature":
            for p in q.answer.split(", "):
                assert p in blob, q.text
        elif q.type == "faq":
            assert q.answer.split()[0] in blob
        elif q.type == "tool":
            assert q.answer in ws.by_id[q.needs[0]["any_of"][0]].text
        elif q.type == "memory":
            assert q.answer in blob


def test_questions_are_not_generated_from_test_files(tmp_path):
    from knapsack.corpus import Workspace

    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("FIXTURE_TOKEN = 123\n\ndef make(a, b):\n    return a\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("RETRIES = 3\n\ndef run(job, retries=RETRIES):\n    return job\n", encoding="utf-8")
    qs = generate_questions(Workspace.from_folder(tmp_path), seed=1)
    assert qs and all("test_a" not in q.text and "FIXTURE_TOKEN" not in q.text for q in qs)
    assert any("RETRIES" in q.text or "run()" in q.text for q in qs)


# ---------------------------------------------------------------------------- the headline, checked rather than asserted in prose
def test_knapsack_beats_dumping_the_corpus_on_cost_and_accuracy(bench):
    r = bench.ab(2000)
    by = {s["key"]: s for s in r["strategies"]}
    assert by["all"]["in_context"] == 1.0
    assert by["synergy"]["tokens"] <= 2000 and by["all"]["tokens"] == bench.ws.total_tokens
    assert by["all"]["cost"]["sim-distractible"] > 10 * by["synergy"]["cost"]["sim-distractible"]
    assert by["synergy"]["accuracy"]["sim-distractible"] > by["all"]["accuracy"]["sim-distractible"] + 0.2
    assert by["synergy"]["in_context"] >= 0.8


def test_knapsack_is_never_worse_than_naive_top_k_at_two_thousand_tokens_on_held_out_questions(bench):
    by = {s["key"]: s for s in bench.ab(2000)["strategies"]}
    assert by["synergy"]["in_context"] >= by["topk"]["in_context"]


def test_more_budget_never_hurts_evidence_much(bench):
    ev = [bench.evaluate([{"solver": "synergy", "budget": b}], readers=["sim-focused"])["strategies"][0]["in_context"] for b in (500, 2000, 8000, 32000)]
    assert ev[0] <= ev[1] <= ev[2] + 0.05 and ev[3] >= ev[1]


def test_sweep_shape(bench):
    s = bench.sweep(budgets=[1000, 4000], solvers=("topk", "synergy"))
    assert s["budgets"] == [1000, 4000] and set(s["series"]) == {"topk", "synergy"}
    assert len(s["series"]["synergy"]["in_context"]) == 2 and s["dump"]["in_context"] == 1.0
    assert all(t <= b for t, b in zip(s["series"]["synergy"]["tokens"], s["budgets"]))


# ---------------------------------------------------------------------------- Claude (fake client, never billed)
class _Resp:
    def __init__(self, text, tokens):
        self._text, self.usage = text, types.SimpleNamespace(input_tokens=tokens)

    def to_dict(self):
        return {"content": [{"type": "text", "text": self._text}]}


class FakeClient:
    """Answers correctly when the answer is in the context, otherwise UNKNOWN; records how it was called."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self._create))
        self.messages = types.SimpleNamespace(create=self._create_plain)

    def _answer(self, kw):
        content = kw["messages"][0]["content"]
        q = content.rsplit("Question: ", 1)[1]
        ans = self.answers[q]
        return _Resp(ans if ans in content.split("</context>")[0] else "UNKNOWN", len(content) // 4)

    def _create(self, **kw):
        self.calls.append(("beta", kw))
        return self._answer(kw)

    def _create_plain(self, **kw):
        self.calls.append(("plain", kw))
        return self._answer(kw)


def test_claude_reader_uses_fallbacks_for_opus_and_plain_calls_otherwise(bench):
    q = bench.questions[0]
    fake = FakeClient({q.text: q.answer})
    ClaudeReader("claude-opus-5-5", fake).answer(q, "<ctx>")
    kind, kw = fake.calls[0]
    assert kind == "beta" and kw["fallbacks"] == "default" and kw["output_config"] == {"effort": "low"} and "tool_choice" not in kw
    ClaudeReader("claude-haiku-5-5", fake).answer(q, "<ctx>")
    assert fake.calls[1][0] == "plain" and "fallbacks" not in fake.calls[1][1]


def test_ab_claude_runs_all_three_strategies_with_a_fake_client(bench):
    fake = FakeClient({q.text: q.answer for q in bench.questions})
    r = bench.ab_claude(ClaudeReader("claude-opus-5-5", fake), 2000, n=4)
    by = {s["key"]: s for s in r["strategies"]}
    assert set(by) == {"all", "topk", "synergy"} and r["n"] == 4
    assert len(fake.calls) == 12
    assert by["synergy"]["tokens"] < by["all"]["tokens"] / 10
    assert all(0.0 <= s["accuracy"] <= 1.0 for s in by.values())


def test_claude_reader_scoring_is_forgiving_about_formatting_but_not_about_unknown(bench):
    q = Question("q", "const", "?", "300", [])
    rd = ClaudeReader("claude-opus-5-5", FakeClient({}))
    assert rd.correct(q, "300") and rd.correct(q, "The value is 300.") and rd.correct(q, "`300`")
    assert not rd.correct(q, "UNKNOWN") and not rd.correct(q, "301")
    assert normalise("A_B-C 1.5") == "a b c 1.5"


def test_claude_errors_become_runtime_errors():
    req = httpx.Request("POST", "http://x")

    class Boom:
        def __init__(self, exc):
            create = lambda **kw: (_ for _ in ()).throw(exc)           # noqa: E731
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))

    q = Question("q", "const", "?", "1", [])
    rate = anthropic.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)
    with pytest.raises(RuntimeError, match="rate limit"):
        ClaudeReader("claude-opus-5-5", Boom(rate)).answer(q, "ctx")
    conn = anthropic.APIConnectionError(request=req)
    with pytest.raises(RuntimeError, match="could not reach"):
        ClaudeReader("claude-opus-5-5", Boom(conn)).answer(q, "ctx")


def test_claude_is_unavailable_without_a_key_or_when_disabled(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("KNAPSACK_DISABLE_CLAUDE", "1")
    assert not claude_available()
    monkeypatch.delenv("KNAPSACK_DISABLE_CLAUDE")
    assert claude_available()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert not claude_available()
    monkeypatch.setenv("KNAPSACK_ANTHROPIC_MODELS", "claude-opus-5-5, claude-sonnet-5-5")
    assert R.claude_models() == ["claude-opus-5-5", "claude-sonnet-5-5"]
    json.dumps(R.claude_models())


def test_two_benchmarks_on_one_workspace_do_not_share_results(ws):
    """Regression: A/B results used to be cached on the workspace by budget alone, so a second question set got the first one's numbers."""
    from knapsack.bench import Benchmark

    a = Benchmark(ws, generate_questions(ws, seed=7))
    b = Benchmark(ws, generate_questions(ws, seed=23))
    ra, rb = a.ab(1000), b.ab(1000)
    assert ra is not rb
    assert [r["id"] for r in ra["strategies"][2]["per_question"]] == [q.id for q in a.questions]
    assert ra["strategies"][2]["per_question"] != rb["strategies"][2]["per_question"]
    assert a.sweep(budgets=[1000], solvers=("topk",)) is not b.sweep(budgets=[1000], solvers=("topk",))
