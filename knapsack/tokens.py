"""Token estimation and text analysis.

``estimate_tokens`` is a model-free approximation of how a BPE tokenizer counts text (words, long words split
every ~7 letters, digit groups of 3, one token per punctuation mark and per newline). It is **additive**: the cost of
two texts joined with a newline is the sum of their costs, which is what lets a knapsack budget be exact.
"""
from __future__ import annotations

import re

_TOK = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")


def estimate_tokens(text: str) -> int:
    n = 0
    for m in _TOK.finditer(text):
        s = m.group(0)
        if s[0].isalpha():
            n += 1 + (len(s) - 1) // 7
        elif s[0].isdigit():
            n += (len(s) + 2) // 3
        else:
            n += 1
    return n + text.count("\n")


STOP = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on", "at", "for", "and", "or", "it", "its", "this", "that", "do", "does", "did",
        "what", "which", "who", "how", "when", "where", "should", "can", "could", "would", "with", "be", "been", "by", "from", "as", "per", "about",
        "me", "my", "our", "you", "your", "i", "we", "if", "then", "than", "so", "not", "no", "any", "all", "use", "used", "using", "tell", "please"}
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def split_identifier(ident: str) -> list[str]:
    parts = []
    for piece in ident.split("_"):
        parts += [p.lower() for p in _CAMEL.findall(piece)]
    return [p for p in parts if p]


def analyze(text: str) -> list[str]:
    """Search terms: whole identifiers plus their parts (``MAX_RETRIES`` -> max_retries, max, retry), stemmed, stopwords removed."""
    out: list[str] = []
    for w in _WORD.findall(text):
        if w[0].isdigit():
            out.append(w)
            continue
        parts = split_identifier(w)
        if len(parts) > 1:
            out.append("_".join(stem(p) for p in parts))
        for p in parts:
            if p not in STOP and (len(p) > 1 or p.isdigit()):
                out.append(stem(p))
    return out
