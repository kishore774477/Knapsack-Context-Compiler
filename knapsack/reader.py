"""Readers: how well can a model answer from a packed context?

Two *simulated* readers need no API key. They are not oracles: each has a documented behaviour profile built from effects that
are well known for long-context models, and every number they produce is a function of the context you hand them.

* **Evidence present?** The answer needs every evidence group of the question (one chunk of each group, at the required
  resolution). Anything beyond the model's *window* is cut off the end. No evidence: the model can only guess.
* **Dilution.** Irrelevant tokens make a model less likely to use the evidence: ``1 - dilution x log2(irrelevant / 2000)``,
  capped at 50 percent, for contexts with more than 2k irrelevant tokens.
* **Lost in the middle.** Evidence in the middle of a long context is used less than evidence at the start or end:
  ``1 - mid x 4u(1-u) x min(1, tokens / 16k)`` for evidence at relative position ``u``.

``sim-focused`` is a strong long-context model (200k window, mild dilution). ``sim-distractible`` is a typical one (32k window,
real dilution, strong middle effect). The *objective* numbers next to them (evidence in context, tokens, cost) do not depend on
any profile; and ``ClaudeReader`` runs the same A/B against a real model.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    title: str
    window: int
    base: float
    dilution: float
    mid: float
    guess: float
    price_in: float          # USD per million input tokens


PROFILES = {
    "sim-focused": Profile("sim-focused", "A strong long-context model", 200_000, 0.97, 0.03, 0.12, 0.03, 4.0),
    "sim-distractible": Profile("sim-distractible", "A typical model: 32k window, distractible", 32_000, 0.95, 0.07, 0.40, 0.03, 4.0),
}
PRICE_OUT = 20.0


def question_tokens(q) -> int:
    return len(q.text) // 4 + 20


def read(profile: Profile, packed, q) -> dict:
    """Expected probability that the reader answers question ``q`` correctly from ``packed``."""
    items = packed.items
    kept = [it for it in items if it["end"] <= profile.window]
    T = kept[-1]["end"] if kept else 0
    ids_by_group = [g["any_of"] for g in q.needs]
    relevant = {i for g in ids_by_group for i in g}
    R = sum(it["tokens"] for it in kept if it["id"] in relevant)
    I = max(T - R, 0)
    dil = min(0.5, profile.dilution * max(0.0, math.log2(max(I, 1) / 2000)))

    def satisfied(pool, g):
        found = [it for it in pool if it["id"] in g["any_of"] and (it["variant"] == "full" or g["level"] == "skeleton")]
        return found

    in_context = all(satisfied(items, g) for g in q.needs)
    posf, ok = 1.0, True
    for g in q.needs:
        found = satisfied(kept, g)
        if not found:
            ok = False
            break
        best = 1.0
        for it in found:
            u = (it["start"] + it["end"]) / 2 / max(T, 1)
            best = min(best, 1 - profile.mid * 4 * u * (1 - u) * min(1.0, T / 16000))
        posf *= max(best, 0.0)
    p = profile.base * (1 - dil) * posf if ok else profile.guess
    return {"p": round(p, 4), "in_context": in_context, "in_window": ok, "tokens_read": T, "tokens_sent": packed.tokens, "irrelevant": I, "dilution": round(dil, 3),
            "position": round(posf, 3), "cost": (packed.tokens + question_tokens(q)) * profile.price_in / 1e6 + 150 * PRICE_OUT / 1e6}


# ---------------------------------------------------------------------------- the real thing (billed)
FALLBACK = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}
SYSTEM = ("You answer questions about a software platform using ONLY the context provided. Reply with just the answer: a value, a name or a short phrase, "
          "no explanation. If the context does not contain the answer, reply exactly: UNKNOWN")


def claude_available() -> bool:
    if os.getenv("KNAPSACK_DISABLE_CLAUDE") == "1":
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def claude_models() -> list[str]:
    return [m.strip() for m in os.getenv("KNAPSACK_ANTHROPIC_MODELS", "claude-opus-5-5").split(",") if m.strip()]


def normalise(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", " ", str(s).lower()).strip()


class ClaudeReader:
    billed = True

    def __init__(self, model: str, client=None):
        self.model = model
        self.name = f"claude:{model}"
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.price_in = {"claude-opus-5-5": 4.0, "claude-sonnet-5-5": 2.0, "claude-haiku-5-5": 0.1, "claude-fable-5-2": 8.0}.get(model, 4.0)

    def answer(self, q, context: str) -> tuple[str, int]:
        import anthropic
        params = dict(model=self.model, max_tokens=300, system=SYSTEM, messages=[{"role": "user", "content": f"<context>\n{context}\n</context>\n\nQuestion: {q.text}"}],
                      output_config={"effort": os.getenv("KNAPSACK_ANTHROPIC_EFFORT", "low")})
        try:
            resp = (self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
                    if self.model in FALLBACK else self.client.messages.create(**params))
        except anthropic.RateLimitError as e:
            raise RuntimeError(f"Claude rate limit: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RuntimeError("could not reach the Claude API") from e
        text = " ".join(b.get("text", "") for b in resp.to_dict()["content"] if b.get("type") == "text").strip()
        used = getattr(getattr(resp, "usage", None), "input_tokens", 0) or 0
        return text, used

    def correct(self, q, reply: str) -> bool:
        a, r = normalise(q.answer), normalise(reply)
        return bool(a) and (a in r or r in a and len(r) > 2)
