"""Turn a folder into chunks: the items a knapsack chooses between.

Every chunk has a **cost** (its tokens, including a one-line header), may have a cheaper **outline** (a signature, a tool name
and description, a heading and first sentence), and is linked to the chunks it depends on (a function to the constants it
reads, a doc section to the code it describes). Chunk kinds: ``code``, ``docs``, ``tool`` (tool/function schemas),
``memory`` (notes about the user), ``other``.
"""
from __future__ import annotations

import ast
import builtins
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .tokens import estimate_tokens

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".pytest_cache", ".idea", ".vscode", "data"}
EXTS = {".py", ".md", ".txt", ".json", ".jsonl", ".js", ".ts", ".tsx", ".jsx", ".yaml", ".yml", ".toml", ".html", ".css", ".sh", ".rst"}
MAX_FILE = 400_000
BUILTINS = set(dir(builtins))


@dataclass
class Chunk:
    id: str
    path: str
    kind: str
    name: str
    text: str
    skeleton: str | None = None
    meta: dict = field(default_factory=dict)
    defs: set = field(default_factory=set)
    refs: set = field(default_factory=set)
    deps: list = field(default_factory=list)          # [(chunk id, weight)]
    line: int = 1
    tokens: int = 0
    skel_tokens: int | None = None

    @property
    def module(self) -> str:
        return Path(self.path).stem

    def render(self, variant: str = "full") -> str:
        if variant == "skeleton" and self.skeleton is not None:
            return f"### {self.path} · {self.name} (outline)\n{self.skeleton}\n"
        return f"### {self.path} · {self.name}\n{self.text}\n"

    def finalize(self) -> "Chunk":
        self.tokens = estimate_tokens(self.render("full"))
        self.skel_tokens = estimate_tokens(self.render("skeleton")) if self.skeleton is not None else None
        if self.skel_tokens is not None and self.skel_tokens >= self.tokens * 0.8:
            self.skeleton, self.skel_tokens = None, None          # an outline that saves nothing is not an option
        return self

    def light(self) -> dict:
        return {"id": self.id, "path": self.path, "kind": self.kind, "name": self.name, "tokens": self.tokens, "skel_tokens": self.skel_tokens}


# ---------------------------------------------------------------------------- python
def _first_line(doc: str | None) -> str:
    return (doc or "").strip().splitlines()[0].strip() if doc and doc.strip() else ""


def _literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def chunk_python(path: str, src: str) -> list[Chunk]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return chunk_text(path, src, "code")
    lines = src.splitlines()
    out: list[Chunk] = []
    head_nodes = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    imports: dict[str, tuple[str, str]] = {}
    consts: dict[str, object] = {}
    head_defs: set[str] = set()
    for n in head_nodes:
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                imports[a.asname or a.name] = ((n.module or "").split(".")[-1], a.name)
        targets = []
        if isinstance(n, ast.Assign):
            targets = [(t.id, n.value) for t in n.targets if isinstance(t, ast.Name)]
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
            targets = [(n.target.id, n.value)]
        for name, value in targets:
            head_defs.add(name)
            v = _literal(value)
            if v is not None and name.isupper() and not name.startswith("_"):
                consts[name] = v
    if head_nodes:
        segs = [("\n".join(lines[(min([d.lineno for d in getattr(n, "decorator_list", [])] + [n.lineno]) - 1):n.end_lineno])) for n in head_nodes]
        text = "\n".join(segs)
        doc = ast.get_docstring(tree)
        sk = (f'"""{_first_line(doc)}"""\n' if doc else "") + ("# constants: " + ", ".join(consts) if consts else "# (no constants)")
        c = Chunk(f"{path}#head", path, "code", "head", text, sk, {"imports": imports, "constants": consts, "doc_first": _first_line(doc)},
                  defs=head_defs, line=head_nodes[0].lineno)
        out.append(c)
    for n in tree.body:
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start = min([d.lineno for d in n.decorator_list] + [n.lineno])
        text = "\n".join(lines[start - 1:n.end_lineno])
        doc = ast.get_docstring(n)
        body0 = n.body[0].lineno if n.body else n.lineno + 1
        sig = "\n".join(lines[start - 1:body0 - 1]) if body0 - 1 >= start else lines[start - 1]
        refs = {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)} - BUILTINS
        meta: dict = {"imports": imports, "module": Path(path).stem, "doc_first": _first_line(doc)}
        if isinstance(n, ast.ClassDef):
            fields = [t.target.id for t in n.body if isinstance(t, ast.AnnAssign) and isinstance(t.target, ast.Name)]
            sk = sig + (f'\n    """{_first_line(doc)}"""' if doc else "") + (f"\n    # fields: {', '.join(fields)}" if fields else "")
            meta.update(kind="class", fields=fields)
        else:
            args = n.args
            names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
            defaults: dict = {}
            pos = args.posonlyargs + args.args
            for a, d in zip(pos[len(pos) - len(args.defaults):], args.defaults):
                defaults[a.arg] = ("name", d.id) if isinstance(d, ast.Name) else ("const", _literal(d))
            for a, d in zip(args.kwonlyargs, args.kw_defaults):
                if d is not None:
                    defaults[a.arg] = ("name", d.id) if isinstance(d, ast.Name) else ("const", _literal(d))
            sk = sig + (f'\n    """{_first_line(doc)}"""' if doc else "") + "\n    ..."
            meta.update(kind="function", params=[p for p in names if p not in ("self", "cls")], defaults=defaults)
        out.append(Chunk(f"{path}#{n.name}", path, "code", n.name, text, sk, meta, defs={n.name}, refs=refs, line=start))
    return out


# ---------------------------------------------------------------------------- markdown / text
HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
CAPS = re.compile(r"\b[A-Z][A-Z0-9_]{3,}\b")
TICKS = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")


def chunk_markdown(path: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    sections: list[tuple[str, int, list[str]]] = []
    cur: tuple[str, int, list[str]] | None = None
    for i, ln in enumerate(lines, 1):
        m = HEADING.match(ln)
        if m:
            if cur:
                sections.append(cur)
            cur = (m.group(2).strip(), i, [ln])
        else:
            if cur is None:
                cur = ("intro", i, [])
            cur[2].append(ln)
    if cur:
        sections.append(cur)
    out, seen = [], {}
    for title, line, body in sections:
        body_text = "\n".join(body).strip("\n")
        if not body_text.strip():
            continue
        seen[title] = seen.get(title, 0) + 1
        name = title if seen[title] == 1 else f"{title} ({seen[title]})"
        meta: dict = {"title": title}
        rows = {}
        for ln in body:
            if ln.startswith("|") and not re.match(r"^\|[\s\-|:]+\|?$", ln):
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                if len(cells) >= 2 and cells[0].lower() not in ("setting", "name", "key"):
                    rows[cells[0]] = cells[1]
        if rows:
            meta["table"] = rows
        qa = re.match(r"^Q:\s*(.*)$", title)
        if qa:
            ans = " ".join(l.strip() for l in body[1:] if l.strip())
            meta["faq"] = {"q": qa.group(1).strip(), "a": re.sub(r"^A:\s*", "", ans)}
        first = next((l.strip() for l in body[1:] if l.strip() and not l.startswith("|") and not l.startswith("#")), "")
        sk = (body[0] if HEADING.match(body[0]) else f"# {title}") + (f"\n{first[:160]}" if first else "")
        refs = set(CAPS.findall(body_text)) | set(TICKS.findall(body_text))
        out.append(Chunk(f"{path}#{name}", path, "docs", name, body_text, sk, meta, refs=refs, line=line))
    return out


def chunk_text(path: str, text: str, kind: str = "other", target: int = 320) -> list[Chunk]:
    paras = re.split(r"\n\s*\n", text.strip())
    out, buf, n, start = [], [], 0, 1
    for p in paras:
        t = estimate_tokens(p)
        if buf and n + t > target:
            out.append("\n\n".join(buf).strip())
            buf, n = [], 0
        buf.append(p)
        n += t
    if buf:
        out.append("\n\n".join(buf))
    chunks = []
    for i, body in enumerate(out, 1):
        first = body.strip().splitlines()[0][:100] if body.strip() else ""
        chunks.append(Chunk(f"{path}#part{i}", path, kind, f"part {i}", body, first + " …", {"first": first}, line=start))
    return chunks


# ---------------------------------------------------------------------------- tools and memories
def _tool_list(data):
    if isinstance(data, dict) and isinstance(data.get("tools"), list):
        data = data["tools"]
    if isinstance(data, list) and data and all(isinstance(t, dict) and "name" in t and ("description" in t or "inputSchema" in t or "parameters" in t) for t in data):
        return data
    return None


def chunk_json(path: str, text: str) -> list[Chunk]:
    try:
        data = json.loads(text)
    except ValueError:
        return chunk_text(path, text)
    tools = _tool_list(data)
    if tools is not None:
        return [Chunk(f"{path}#{t['name']}", path, "tool", t["name"], json.dumps(t, indent=2), f"{t['name']}: {t.get('description', '')}",
                      {"tool_name": t["name"], "description": t.get("description", "")}, defs={t["name"]}) for t in tools]
    if isinstance(data, dict) and len(data) > 1 and estimate_tokens(text) > 500:
        return [Chunk(f"{path}#{k}", path, "other", str(k), json.dumps({k: v}, indent=2), f"{k}: …", {}) for k, v in data.items()]
    return chunk_text(path, text)


def chunk_jsonl(path: str, text: str) -> list[Chunk]:
    out = []
    for i, ln in enumerate(text.splitlines(), 1):
        ln = ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        note = d.get("note") or d.get("text") or d.get("content") or json.dumps(d)
        topic = d.get("topic") or d.get("title") or ""
        body = f"{topic}: {note}" if topic else str(note)
        out.append(Chunk(f"{path}#{i}", path, "memory", topic or f"note {i}", body, None, {"topic": topic, "note": str(note)}, line=i))
    return out


# ---------------------------------------------------------------------------- workspace
class Workspace:
    def __init__(self, name: str, root: str):
        self.name, self.root = name, root
        self.chunks: list[Chunk] = []
        self.by_id: dict[str, Chunk] = {}
        self.index = None                 # built lazily by ranker.Ranker
        self.cache: dict = {}

    # ---- building
    @classmethod
    def from_folder(cls, folder: str | Path, name: str | None = None) -> "Workspace":
        folder = Path(folder).resolve()
        if not folder.is_dir():
            raise ValueError(f"not a folder: {folder}")
        ws = cls(name or folder.name, str(folder))
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix.lower() not in EXTS or p.stat().st_size > MAX_FILE:
                    continue
                rel = p.relative_to(folder).as_posix()
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                ws._add_file(rel, text)
        ws._link()
        return ws

    def _add_file(self, rel: str, text: str) -> None:
        ext = Path(rel).suffix.lower()
        if ext == ".py":
            cs = chunk_python(rel, text)
        elif ext in (".md", ".rst"):
            cs = chunk_markdown(rel, text)
        elif ext == ".json":
            cs = chunk_json(rel, text)
        elif ext == ".jsonl":
            cs = chunk_jsonl(rel, text)
        else:
            cs = chunk_text(rel, text, "code" if ext in (".js", ".ts", ".tsx", ".jsx", ".sh", ".html", ".css") else "other")
        for c in cs:
            if "memor" in rel.lower() and c.kind != "memory" and ext in (".md", ".txt"):
                c.kind = "memory"
            if c.id in self.by_id:
                c.id += f"~{len(self.by_id)}"
            self.chunks.append(c.finalize())
            self.by_id[c.id] = c

    def _link(self) -> None:
        """Dependency edges: a chunk -> the chunk that defines each name it uses."""
        by_stem: dict[str, list[Chunk]] = {}
        heads_by_stem: dict[str, list[Chunk]] = {}
        for c in self.chunks:
            if c.kind == "code" and c.path.endswith(".py"):
                by_stem.setdefault(c.module, []).append(c)
                if c.name == "head":
                    heads_by_stem.setdefault(c.module, []).append(c)
        file_defs: dict[str, dict[str, Chunk]] = {}
        for c in self.chunks:
            if c.kind == "code":
                for d in c.defs:
                    file_defs.setdefault(c.path, {})[d] = c
        for c in self.chunks:
            deps: dict[str, float] = {}
            if c.kind == "code" and c.path.endswith(".py") and c.name != "head":
                head = next((h for h in by_stem.get(c.module, []) if h.path == c.path and h.name == "head"), None)
                imports = (head.meta.get("imports", {}) if head else {}) or c.meta.get("imports", {})
                for r in c.refs:
                    own = file_defs.get(c.path, {}).get(r)
                    if own is not None and own is not c:
                        deps[own.id] = 1.0
                    elif r in imports:
                        mod, orig = imports[r]
                        for cand in by_stem.get(mod, []):
                            if orig in cand.defs and cand.path != c.path:
                                deps[cand.id] = 1.0
                                break
            elif c.kind == "docs" and c.refs:
                same = heads_by_stem.get(Path(c.path).stem, [])
                for h in same:
                    if c.refs & h.defs:
                        deps[h.id] = 0.6
            c.deps = sorted((d, self._dep_weight(d, w)) for d, w in deps.items())

    def _dep_weight(self, dep_id: str, w: float) -> float:
        """How much a dependency matters to understanding the chunk that uses it: settings a lot, exception classes barely."""
        d = self.by_id[dep_id]
        if d.kind == "code" and d.name.endswith(("Error", "Exception", "Unavailable")):
            return round(w * 0.15, 3)
        if d.kind == "code" and d.name != "head":
            return round(w * 0.5, 3)
        return w

    # ---- queries
    @property
    def total_tokens(self) -> int:
        return sum(c.tokens for c in self.chunks)

    def summary(self) -> dict:
        kinds: dict[str, dict] = {}
        files: dict[str, dict] = {}
        for c in self.chunks:
            k = kinds.setdefault(c.kind, {"chunks": 0, "tokens": 0})
            k["chunks"] += 1
            k["tokens"] += c.tokens
            f = files.setdefault(c.path, {"path": c.path, "kind": c.kind, "chunks": 0, "tokens": 0})
            f["chunks"] += 1
            f["tokens"] += c.tokens
        edges = sum(len(c.deps) for c in self.chunks)
        return {"name": self.name, "root": self.root, "chunks": len(self.chunks), "tokens": self.total_tokens, "kinds": kinds, "edges": edges,
                "files": sorted(files.values(), key=lambda f: -f["tokens"]), "outlines": sum(1 for c in self.chunks if c.skeleton is not None)}
