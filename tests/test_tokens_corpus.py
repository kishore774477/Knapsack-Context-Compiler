import ast
import json
from pathlib import Path

from knapsack.corpus import Workspace, chunk_json, chunk_jsonl, chunk_markdown, chunk_python, chunk_text
from knapsack.tokens import analyze, estimate_tokens, split_identifier

PY = '''"""Billing."""
import os
from .config import TTL

BATCH_SIZE = 50
_CACHE = {}
NAME = "billing"


class InvoiceError(Exception):
    """Raised when an invoice is bad."""


def get_invoice(invoice_id, include_lines=False, ttl=TTL, batch=BATCH_SIZE):
    """Fetch one invoice."""
    return invoice_id, include_lines, ttl, batch


def _private(x):
    return x
'''

MD = """# Billing

Intro text.

## Settings

| Setting | Value |
|---|---|
| BATCH_SIZE | 50 |
| TTL | 300 |

## FAQ

### Q: How long are invoices kept?

A: 90 days.
"""


# ---------------------------------------------------------------------------- tokens
def test_tokens_basic_counts():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello") == 1
    assert estimate_tokens("hello world") == 2
    assert estimate_tokens("a_very_long_identifier_name") > estimate_tokens("short")
    assert estimate_tokens("x\ny") == 3                       # two words and a newline
    assert estimate_tokens("12345678") == 3                   # digit groups of three


def test_tokens_are_additive_across_chunks():
    a, b = "### a\nsome text here\n", "### b\nmore, with punctuation!\n"
    assert estimate_tokens(a + b) == estimate_tokens(a) + estimate_tokens(b)


def test_identifier_splitting_and_analysis():
    assert split_identifier("getInvoiceByID") == ["get", "invoice", "by", "id"]
    assert split_identifier("BATCH_SIZE") == ["batch", "size"]
    words = analyze("What is the default batch size of get_invoice()?")
    assert "batch" in words and "invoice" in words
    assert "the" not in words and "what" not in words         # stopwords drop out


# ---------------------------------------------------------------------------- chunkers
def test_python_chunks_head_class_function():
    cs = {c.name: c for c in chunk_python("billing.py", PY)}
    assert set(cs) >= {"head", "InvoiceError", "get_invoice", "_private"}
    head = cs["head"]
    assert head.meta["constants"] == {"BATCH_SIZE": 50, "NAME": "billing"}      # private names are not constants
    f = cs["get_invoice"]
    assert f.meta["kind"] == "function"
    assert f.meta["params"] == ["invoice_id", "include_lines", "ttl", "batch"]
    assert f.meta["defaults"]["ttl"] == ("name", "TTL") and f.meta["defaults"]["batch"] == ("name", "BATCH_SIZE")
    assert f.meta["defaults"]["include_lines"][1] is False
    assert f.id == "billing.py#get_invoice"


def test_python_outline_is_cheaper_and_keeps_the_signature():
    body = "\n".join(f"    step_{i} = compute_something(invoice_id, {i}) + another_value_{i}" for i in range(12))
    ws = Workspace("t", ".")
    ws._add_file("billing.py", f'def get_invoice(invoice_id, ttl=300):\n    """Fetch one invoice."""\n{body}\n    return invoice_id\n')
    f = ws.by_id["billing.py#get_invoice"]
    assert f.skeleton is not None and f.skel_tokens < f.tokens * 0.8
    assert "def get_invoice(" in f.render("skeleton") and "compute_something" not in f.render("skeleton")
    assert "(outline)" in f.render("skeleton")


def test_an_outline_that_saves_nothing_is_dropped():
    ws = Workspace("t", ".")
    ws._add_file("billing.py", "def tiny(a):\n    return a\n")
    assert ws.by_id["billing.py#tiny"].skeleton is None


def test_python_syntax_error_does_not_crash():
    cs = chunk_python("bad.py", "def broken(:\n  pass\n")
    assert cs and all(c.kind in ("code", "other") for c in cs)


def test_markdown_sections_tables_and_faq():
    cs = chunk_markdown("billing.md", MD)
    tables = [c for c in cs if c.meta.get("table")]
    assert tables and tables[0].meta["table"] == {"BATCH_SIZE": "50", "TTL": "300"}
    faq = [c for c in cs if c.meta.get("faq")]
    assert faq and faq[0].meta["faq"] == {"q": "How long are invoices kept?", "a": "90 days."}
    assert all(c.kind == "docs" for c in cs)


def test_json_tool_lists_and_jsonl_memories():
    tools = [{"name": "get_invoice", "description": "Fetch one invoice by its id.", "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}}}]
    ws = Workspace("t", ".")
    ws._add_file("tools/tools.json", json.dumps({"tools": tools}))
    cs = ws.chunks
    assert cs and cs[0].kind == "tool" and cs[0].meta["tool_name"] == "get_invoice"
    assert cs[0].skeleton is None or cs[0].skel_tokens < cs[0].tokens
    assert chunk_json("tools/tools.json", json.dumps({"tools": tools}))[0].meta["description"].startswith("Fetch one invoice")
    mem = chunk_jsonl("memory/notes.jsonl", json.dumps({"topic": "dark mode", "note": "prefers dark mode"}) + "\n")
    assert mem and mem[0].kind == "memory" and mem[0].meta["topic"] == "dark mode"


def test_plain_text_is_split_near_the_target_size():
    text = "\n\n".join(f"paragraph {i} " + "word " * 80 for i in range(10))
    cs = chunk_text("notes.txt", text, target=300)
    assert len(cs) > 3 and all(c.kind == "other" for c in cs)


def test_dependencies_point_from_users_to_definitions():
    ws = Workspace("t", ".")
    ws._add_file("config.py", "TTL = 300\n")
    ws._add_file("billing.py", PY.replace("from .config import TTL", "from config import TTL"))
    ws._link()
    f = ws.by_id["billing.py#get_invoice"]
    assert "config.py#head" in {d for d, _ in f.deps}
    err = [w for d, w in f.deps if d.endswith("#InvoiceError")]
    assert not err or err[0] < 0.5                              # exception classes are weak links


# ---------------------------------------------------------------------------- workspace
def test_from_folder_skips_junk_and_counts(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("X = 1\n\ndef f(a):\n    return a\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "junk.py").write_text("Y = 2\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "v.py").write_text("Z = 3\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Hi\n\nSome text.\n", encoding="utf-8")
    (tmp_path / "pic.png").write_bytes(b"\x89PNG")
    ws = Workspace.from_folder(tmp_path)
    paths = {c.path for c in ws.chunks}
    assert paths == {"src/a.py", "README.md"}
    s = ws.summary()
    assert s["chunks"] == len(ws.chunks) and s["tokens"] == ws.total_tokens == sum(c.tokens for c in ws.chunks)


def test_from_folder_rejects_a_file(tmp_path: Path):
    f = tmp_path / "x.py"
    f.write_text("a=1\n", encoding="utf-8")
    try:
        Workspace.from_folder(f)
    except ValueError as e:
        assert "not a folder" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_demo_workspace_shape(ws):
    assert 400 <= len(ws.chunks) <= 700
    assert 50_000 <= ws.total_tokens <= 80_000
    assert {c.kind for c in ws.chunks} >= {"code", "docs", "tool", "memory"}
    assert sum(len(c.deps) for c in ws.chunks) > 200


def test_generated_python_is_valid_python(demo_dir):
    files = list(Path(demo_dir).rglob("*.py"))
    assert len(files) >= 24
    for f in files:
        ast.parse(f.read_text(encoding="utf-8"))


def test_generation_is_deterministic(tmp_path):
    from knapsack.generate import generate

    generate(tmp_path / "a", seed=42)
    generate(tmp_path / "b", seed=42)
    for f in (tmp_path / "a").rglob("*"):
        if f.is_file():
            assert f.read_bytes() == (tmp_path / "b" / f.relative_to(tmp_path / "a")).read_bytes()
