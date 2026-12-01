"""Generate the demo workspace: a synthetic mid-sized platform (code, docs, tool schemas, notes about the user).

It is deliberately *realistic in its difficulty*: dozens of modules share constant names (every module has MAX_RETRIES and
BATCH_SIZE with a different value), functions read defaults from a shared ``config`` module (multi-hop questions), the docs
repeat the code's settings, and a pile of near-identical tool schemas competes for the same words. ~64k estimated tokens, the
size where "just paste the repo" starts to hurt. Deterministic: the same seed gives the same files.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

MODULES = [
    ("payments", "payment", "charge", "Payments"), ("invoicing", "invoice", "issue", "Billing"), ("auth", "credential", "verify", "Identity"),
    ("sessions", "session", "refresh", "Identity"), ("search", "document", "index", "Search"), ("indexing", "shard", "rebuild", "Search"),
    ("notifications", "notification", "dispatch", "Messaging"), ("emails", "email", "send", "Messaging"), ("scheduling", "job", "schedule", "Platform"),
    ("webhooks", "webhook", "deliver", "Integrations"), ("exports", "export", "generate", "Data"), ("imports", "import", "ingest", "Data"),
    ("analytics", "event", "aggregate", "Data"), ("reporting", "report", "render", "Data"), ("storage", "object", "store", "Infra"),
    ("uploads", "upload", "accept", "Infra"), ("thumbnails", "thumbnail", "resize", "Media"), ("transcoding", "transcode", "encode", "Media"),
    ("recommendations", "recommendation", "rank", "ML"), ("ranking", "score", "compute", "ML"), ("fraud", "alert", "screen", "Risk"),
    ("risk", "assessment", "evaluate", "Risk"), ("inventory", "stock", "reserve", "Commerce"), ("shipping", "shipment", "dispatch", "Commerce"),
    ("tax", "levy", "calculate", "Finance"), ("pricing", "quote", "price", "Commerce"), ("coupons", "coupon", "redeem", "Commerce"),
    ("support", "ticket", "triage", "Support"), ("chat", "message", "relay", "Support"), ("audit", "record", "append", "Compliance"),
]
N_MODULES = 24

CONFIG = [("GLOBAL_TIMEOUT_SECONDS", 45), ("DEFAULT_REGION", "ap-south-1"), ("DEFAULT_CURRENCY", "INR"), ("MAX_CONCURRENCY", 16), ("SERVICE_NAME", "atlas"),
          ("API_VERSION", "v3"), ("TRACE_SAMPLE_RATE", 0.15), ("DEFAULT_LOCALE", "en-IN"), ("HEALTHCHECK_INTERVAL_SECONDS", 20),
          ("SHUTDOWN_GRACE_SECONDS", 25), ("MAX_REQUEST_ID_LENGTH", 64), ("LOG_LEVEL", "INFO")]

CONST_DESC = {"MAX_RETRIES": "Maximum retry attempts for transient failures", "BACKOFF_BASE_SECONDS": "First wait before a retry; doubles each attempt",
              "DEFAULT_PAGE_SIZE": "Rows per page when the caller does not ask", "MAX_PAYLOAD_KB": "Largest request body accepted, in kilobytes",
              "BATCH_SIZE": "Items sent per batch call", "RATE_LIMIT_PER_MINUTE": "Requests allowed per minute to the upstream",
              "CACHE_TTL_SECONDS": "How long a cached entry stays fresh"}

HEAD = '''"""@Title@: @blurb@."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

from .config import GLOBAL_TIMEOUT_SECONDS, DEFAULT_REGION, MAX_CONCURRENCY
from .errors import TransportError, ServiceUnavailable

@consts@
'''

CLASS = '''@dataclass
class @Noun@:
    """A @noun@ record as stored by the @module@ service."""

    id: str
    status: str
    @field@: @ftype@
    created_at: float

    def is_active(self) -> bool:
        """Whether the @noun@ can still be changed."""
        return self.status in ("pending", "active")
'''

FUNCS = {
"get": '''def get_@noun@(client, @noun@_id: str, timeout: float = GLOBAL_TIMEOUT_SECONDS) -> @Noun@:
    """Fetch one @noun@ by id.

    Transport errors are retried up to ``MAX_RETRIES`` times with exponential backoff starting at
    ``BACKOFF_BASE_SECONDS``. Raises ``LookupError`` when the service answers 404.
    """
    for attempt in range(MAX_RETRIES + 1):
        try:
            reply = client.get(f"/@module@/{@noun@_id}", timeout=timeout)
        except TransportError:
            time.sleep(BACKOFF_BASE_SECONDS * (2 ** attempt))
            continue
        if reply.status == 404:
            raise LookupError(@noun@_id)
        return @Noun@(**reply.json())
    raise ServiceUnavailable("@module@")
''',
"list": '''def list_@noun@s(client, cursor: str | None = None, page_size: int = DEFAULT_PAGE_SIZE) -> list[@Noun@]:
    """List @noun@s newest first, ``DEFAULT_PAGE_SIZE`` per page unless ``page_size`` is given.

    Pass the cursor returned by the previous call to continue. The bulk helpers fetch at most
    ``MAX_CONCURRENCY`` pages in parallel.
    """
    params = {"limit": min(page_size, 500)}
    if cursor:
        params["cursor"] = cursor
    reply = client.get("/@module@", params=params, timeout=GLOBAL_TIMEOUT_SECONDS)
    return [@Noun@(**row) for row in reply.json()["items"]]
''',
"create": '''def create_@noun@(client, payload: dict, region: str = DEFAULT_REGION) -> @Noun@:
    """Create a @noun@ in ``region``.

    Payloads larger than ``MAX_PAYLOAD_KB`` kilobytes are rejected before any request is made.
    """
    size_kb = len(repr(payload)) / 1024
    if size_kb > MAX_PAYLOAD_KB:
        raise ValueError(f"@noun@ payload is {size_kb:.0f} KB, the limit is {MAX_PAYLOAD_KB} KB")
    reply = client.post("/@module@", json=payload, headers={"x-region": region})
    return @Noun@(**reply.json())
''',
"batch": '''def @verb@_@noun@_batch(client, items: Iterable[dict], batch_size: int = BATCH_SIZE) -> int:
    """@Verb@ @noun@s in batches of ``BATCH_SIZE`` and return how many succeeded.

    Calls are spaced so the service never sees more than ``RATE_LIMIT_PER_MINUTE`` requests per minute.
    """
    delay = 60.0 / RATE_LIMIT_PER_MINUTE
    done, pending = 0, []
    for item in items:
        pending.append(item)
        if len(pending) == batch_size:
            done += _flush(client, pending)
            pending = []
            time.sleep(delay)
    if pending:
        done += _flush(client, pending)
    return done
''',
"flush": '''def _flush(client, batch: list[dict]) -> int:
    """Send one batch and count the items the service accepted."""
    reply = client.post("/@module@/batch", json={"items": batch}, timeout=GLOBAL_TIMEOUT_SECONDS)
    return int(reply.json().get("accepted", 0))
''',
"cache": '''def cached_@noun@(client, @noun@_id: str, ttl: int = CACHE_TTL_SECONDS) -> @Noun@:
    """Return a cached @noun@, refetching when the entry is older than ``CACHE_TTL_SECONDS`` seconds."""
    hit = _CACHE.get(@noun@_id)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    value = get_@noun@(client, @noun@_id)
    _CACHE[@noun@_id] = (time.time(), value)
    return value
''',
"validate": '''def validate_@noun@(data: dict, max_name_length: int = @maxname@) -> list[str]:
    """Return the problems found in a @noun@ payload (empty when it is valid)."""
    problems = []
    if not data.get("name"):
        problems.append("name is required")
    elif len(data["name"]) > max_name_length:
        problems.append(f"name is longer than {max_name_length} characters")
    if data.get("status") not in (None, "pending", "active", "closed"):
        problems.append("unknown status")
    return problems
''',
}

FIELDS = [("amount", "float"), ("owner", "str"), ("region", "str"), ("priority", "int"), ("label", "str"), ("score", "float")]
ERRORS = '''"""Errors shared by every service."""


class TransportError(Exception):
    """The network call failed before a response arrived."""


class ServiceUnavailable(Exception):
    """The service stayed unavailable after every retry."""
'''

MEMORY_TOPICS = [
    ("deployment windows", "Prefers deploys on Tuesday or Wednesday mornings and never on Fridays."),
    ("code review turnaround", "Expects reviews within 4 working hours for anything under 200 lines."),
    ("on-call rotation", "Is on call every third week and hands over on Monday at 10:00 IST."),
    ("editor", "Uses Neovim with the LSP plugin and keeps the leader key on space."),
    ("standup time", "Daily standup is at 09:45 IST and must stay under 15 minutes."),
    ("commit messages", "Wants commit subjects in the imperative mood, at most 60 characters."),
    ("test policy", "Will not merge without a regression test for every bug fix."),
    ("preferred language", "Writes new services in Python and reserves Go for latency-critical paths."),
    ("database choice", "Defaults to PostgreSQL and only adds Redis for caching and rate limits."),
    ("meeting-free day", "Keeps Thursday free of meetings for focused work."),
    ("incident severity", "Treats anything customer-visible for over 10 minutes as severity 2."),
    ("coffee order", "Drinks a flat white with oat milk, no sugar."),
    ("laptop", "Works on a 14-inch laptop with 32 GB of memory and a second 27-inch monitor."),
    ("working hours", "Starts at 08:30 IST and tries to finish by 17:30."),
    ("documentation style", "Prefers short runbooks with copy-paste commands over long prose."),
    ("logging format", "Wants structured JSON logs with a request id on every line."),
    ("release cadence", "Ships a release every second Wednesday at 14:00 IST."),
    ("branch naming", "Names branches kind/ticket-short-description, for example fix/PAY-231-rounding."),
    ("alert threshold", "Pages only when the error rate stays above 2 percent for 5 minutes."),
    ("travel", "Travels to the Pune office once a month, always the first Monday."),
    ("lunch", "Eats lunch at 13:00 and avoids scheduling anything then."),
    ("slack etiquette", "Prefers threads over direct messages for anything about production."),
    ("estimation", "Estimates in whole days and adds a 30 percent buffer for integrations."),
    ("pairing", "Pairs on Fridays with the newest team member for two hours."),
    ("dashboard tool", "Reads Grafana dashboards first and Kibana only for log search."),
    ("password manager", "Stores every credential in the team vault and never in a repo."),
    ("sprint length", "Runs two-week sprints that start on Monday."),
    ("retro format", "Likes retros with three columns: keep, stop, try."),
    ("feature flags", "Rolls out risky changes to 5 percent of traffic first, then 25, then 100."),
    ("backup policy", "Expects database backups every 6 hours kept for 14 days."),
]

TOOL_TEMPLATES = [
    ("get", "Fetch a single @noun@ by its id, including status and timestamps.", [("id", "string", True), ("expand", "array", False)]),
    ("create", "Create a new @noun@ record in the @module@ service.", [("payload", "object", True), ("idempotency_key", "string", False)]),
    ("list", "List @noun@s newest first with cursor pagination.", [("cursor", "string", False), ("page_size", "integer", False), ("status", "string", False)]),
]


def fill(tpl: str, **kw) -> str:
    for k, v in kw.items():
        tpl = tpl.replace(f"@{k}@", str(v))
    return tpl


def _consts(rng: random.Random, module: str) -> dict:
    return {"MAX_RETRIES": rng.randint(2, 9), "BACKOFF_BASE_SECONDS": round(rng.uniform(0.2, 3.0), 1), "DEFAULT_PAGE_SIZE": rng.choice([10, 20, 25, 50, 100]),
            "MAX_PAYLOAD_KB": rng.choice([64, 128, 256, 512, 1024, 2048, 4096]), "BATCH_SIZE": rng.choice([25, 50, 100, 200, 250, 500, 1000]),
            "RATE_LIMIT_PER_MINUTE": rng.choice([30, 60, 90, 120, 240, 300, 600]), "CACHE_TTL_SECONDS": rng.choice([60, 120, 300, 600, 900, 1800, 3600, 7200, 86400])}


def _module_code(rng, module, noun, verb, team) -> tuple[str, dict]:
    consts = _consts(rng, module)
    const_src = "\n".join(f"{k} = {v!r}" for k, v in consts.items()) + "\n\n_CACHE: dict[str, tuple[float, \"" + noun.capitalize() + "\"]] = {}\n"
    fld, ftype = rng.choice(FIELDS)
    kw = dict(module=module, noun=noun, Noun=noun.capitalize(), verb=verb, Verb=verb.capitalize(), Title=module.capitalize(), team=team, maxname=rng.choice([60, 80, 100, 120, 200]),
              blurb=f"{noun} records and the operations on them", field=fld, ftype=ftype)
    parts = [fill(HEAD, consts=const_src, **kw), fill(CLASS, **kw)] + [fill(FUNCS[k], **kw) for k in ("get", "list", "create", "batch", "flush", "cache", "validate")]
    return "\n\n".join(p.rstrip() + "\n" for p in parts), {**consts, "MAX_NAME_LENGTH": kw["maxname"]}


def _module_docs(rng, module, noun, verb, team, consts) -> str:
    rows = "\n".join(f"| {k} | {v} | {CONST_DESC[k]} |" for k, v in consts.items() if k in CONST_DESC)
    n1, n2, n3, m1, m2 = rng.randint(200, 5000), rng.randint(10, 500), rng.randint(2, 40), rng.randint(5, 30), rng.randint(3, 25)
    return f'''# {module.capitalize()} service

The {module} service owns {noun} records for the platform. It is operated by the {team} team and exposes `get_{noun}`,
`list_{noun}s` and `create_{noun}` to other services. Everything here is configured in `src/{module}.py` and `src/config.py`.

## Configuration

| Setting | Default | Description |
|---|---|---|
{rows}

## Operations

- **get_{noun}** fetches one {noun}, retrying transient failures.
- **list_{noun}s** pages through {noun}s newest first.
- **create_{noun}** validates the payload size and creates the {noun} in a region.
- **{verb}_{noun}_batch** {verb}s many {noun}s while respecting the upstream rate limit.
- **cached_{noun}** serves repeated reads from a short-lived cache.

## Runbook

- If the {noun} queue grows beyond {n1} items for more than {m1} minutes, page the {team} on-call.
- Rolling back a bad {noun} migration takes about {m2} minutes; run `{module} rollback --to previous`.
- Dead-lettered {noun}s are kept for {n3} days before they are deleted.

## FAQ

### Q: How many {noun}s can be created in one request in {module}?
A: At most {n2} {noun}s per request.

### Q: How many days are dead-lettered {noun}s kept in {module}?
A: They are kept for {n3} days.

### Q: Which team operates the {module} service?
A: The {team} team.
'''


def _tools(rng, mods) -> list[dict]:
    out = []
    for module, noun, verb, team in mods:
        for kind, desc, props in rng.sample(TOOL_TEMPLATES, 2):
            props_schema = {n: ({"type": t, "description": f"The {noun} {n.replace('_', ' ')}"} | ({"items": {"type": "string"}} if t == "array" else {})) for n, t, _ in props}
            out.append({"name": f"{kind}_{noun}" + ("s" if kind == "list" else ""), "description": fill(desc, noun=noun, module=module),
                        "inputSchema": {"type": "object", "properties": props_schema, "required": [n for n, _, r in props if r], "additionalProperties": False}})
    return out


ADRS = [
    ("001-use-postgres", "Use PostgreSQL as the system of record", "We evaluated three databases and chose PostgreSQL 15. The decision committee met for 90 minutes and voted 5 to 1."),
    ("002-async-webhooks", "Deliver webhooks asynchronously", "Webhook delivery moves to a queue with a 48 hour retention. Consumers must acknowledge within 10 seconds."),
    ("003-feature-flags", "Gate risky changes behind flags", "Flags default to off and are removed within 30 days of full rollout."),
    ("004-idempotency", "Require idempotency keys on writes", "Every write endpoint accepts an idempotency key that is remembered for 24 hours."),
    ("005-structured-logs", "Emit structured JSON logs", "Logs carry a request id and are retained for 21 days in hot storage."),
    ("006-mono-repo", "Keep services in one repository", "The repository holds 19 services; CI runs only the affected ones, typically in under 12 minutes."),
    ("007-secrets", "Keep secrets in the vault", "Secrets rotate every 90 days; services read them at startup and on SIGHUP."),
    ("008-sla", "Define the public SLA", "The public API targets 99.9 percent monthly availability with a p95 latency under 400 milliseconds."),
]


def generate(target: str | Path, seed: int = 42, n_modules: int = N_MODULES) -> Path:
    target = Path(target)
    rng = random.Random(seed)
    mods = MODULES[:n_modules]
    (target / "src").mkdir(parents=True, exist_ok=True)
    (target / "docs" / "adr").mkdir(parents=True, exist_ok=True)
    (target / "tools").mkdir(exist_ok=True)
    (target / "memories").mkdir(exist_ok=True)
    cfg = "\n".join(f"{k} = {v!r}" for k, v in CONFIG)
    (target / "src" / "config.py").write_text(f'"""Settings shared by every service."""\n\n{cfg}\n', encoding="utf-8")
    (target / "src" / "errors.py").write_text(ERRORS, encoding="utf-8")
    notes = []
    for module, noun, verb, team in mods:
        code, consts = _module_code(rng, module, noun, verb, team)
        (target / "src" / f"{module}.py").write_text(code, encoding="utf-8")
        (target / "docs" / f"{module}.md").write_text(_module_docs(rng, module, noun, verb, team, consts), encoding="utf-8")
        owner = rng.choice(["Priya Nair", "Arjun Mehta", "Divya Rao", "Karthik Iyer", "Meera Shah", "Rohan Das", "Ananya Pillai", "Vikram Singh"])
        notes.append({"topic": f"{module} service owner", "note": f"{owner} owns the {module} service and wants questions in the #{module}-ops channel."})
    for slug, title, body in ADRS:
        (target / "docs" / "adr" / f"{slug}.md").write_text(f"# ADR {slug[:3]}: {title}\n\n## Status\n\nAccepted.\n\n## Decision\n\n{body}\n", encoding="utf-8")
    (target / "README.md").write_text("# Atlas platform\n\nAtlas is a collection of small services for payments, messaging, data and media. Each service has a module in `src/` and a page in `docs/`.\n\n"
                                      "## Layout\n\nShared settings live in `src/config.py`. Tool definitions for agents live in `tools/tools.json`.\n", encoding="utf-8")
    (target / "CHANGELOG.md").write_text("# Changelog\n\n## 3.2.0\n\nAdded batch helpers to every service and raised the default concurrency.\n\n## 3.1.0\n\nIntroduced the shared config module.\n", encoding="utf-8")
    tools = _tools(rng, mods)
    (target / "tools" / "tools.json").write_text(json.dumps({"tools": tools}, indent=2), encoding="utf-8")
    notes += [{"topic": t, "note": n} for t, n in MEMORY_TOPICS]
    (target / "memories" / "user_notes.jsonl").write_text("\n".join(json.dumps(n) for n in notes) + "\n", encoding="utf-8")
    return target
