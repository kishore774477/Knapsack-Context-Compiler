from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from knapsack import server
from knapsack.cli import main


@pytest.fixture(scope="module")
def client(demo_dir, tmp_path_factory):
    app = server.create_app(folder=str(demo_dir), precompute=False)
    with TestClient(app) as c:
        yield c


def test_meta_and_presets(client):
    m = client.get("/api/meta").json()
    assert m["workspace"]["chunks"] > 400 and 2000 in m["presets"] and m["claude"] == []
    assert [s["name"] for s in m["solvers"]][0] == "synergy" and {"edges", "relevance", "file"} == set(m["orders"])
    assert {r["name"] for r in m["readers"]} == {"sim-focused", "sim-distractible"}


def test_corpus_questions_and_chunk_detail(client):
    corp = client.get("/api/corpus").json()
    assert len(corp["chunks"]) == corp["summary"]["chunks"]
    qs = client.get("/api/questions").json()
    assert len(qs) == 48 and {"id", "type", "text", "answer", "needs"} <= set(qs[0])
    cid = next(c["id"] for c in corp["chunks"] if c["name"] == "head" and c["path"].endswith(".py"))
    d = client.get(f"/api/chunk/{quote(cid, safe='/')}").json()
    assert d["text"] and d["id"] == cid and "used_by" in d
    assert client.get("/api/chunk/nope%23nothing").status_code == 404


def test_compile_a_benchmark_question(client):
    q = client.get("/api/questions").json()[0]
    r = client.post("/api/compile", json={"question_id": q["id"], "budget": 2000}).json()
    assert r["packed"]["tokens"] <= 2000 and r["question"]["id"] == q["id"]
    assert r["groups"] and "reading" in r and set(r["reading"]) == {"sim-focused", "sim-distractible"}
    assert r["cost"]["selected"] < r["cost"]["dump"] / 10
    assert r["scores"]                                      # per-chunk relevance signals for the X-ray


def test_compile_a_free_text_task(client):
    r = client.post("/api/compile", json={"task": "how do retries work in the auth module?", "budget": 1500, "solver": "dp", "order": "file"}).json()
    assert r["packed"]["tokens"] <= 1500 and r["question"] is None and "groups" not in r and r["order"] == "file"


@pytest.mark.parametrize("body,status", [
    ({"budget": 2000}, 400),
    ({"task": "x", "budget": 10}, 400),
    ({"task": "x", "budget": 5_000_000}, 400),
    ({"task": "x", "solver": "magic"}, 400),
    ({"task": "x", "order": "sideways"}, 400),
    ({"question_id": "q999"}, 404),
])
def test_compile_validation(client, body, status):
    assert client.post("/api/compile", json=body).status_code == status


def test_ab_and_sweep(client):
    r = client.post("/api/ab", json={"budget": 2000}).json()
    assert [s["key"] for s in r["strategies"]] == ["all", "topk", "synergy"] and len(r["questions"]) == 48
    assert client.post("/api/ab", json={"budget": 10}).status_code == 400
    s = client.get("/api/sweep").json()
    assert set(s["series"]) == {"topk", "density", "synergy"} and s["computing"] is False


def test_claude_endpoint_refuses_without_a_key(client):
    assert client.post("/api/ab_claude", json={"model": "claude-opus-5-5"}).status_code == 400


def test_index_another_folder_and_switch_back(client, tmp_path, demo_dir):
    (tmp_path / "app.py").write_text("RETRIES = 3\n\ndef run(job, retries=RETRIES):\n    return job\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# App\n\nRuns jobs.\n", encoding="utf-8")
    r = client.post("/api/workspace", json={"folder": str(tmp_path)})
    assert r.status_code == 200 and r.json()["workspace"]["chunks"] >= 3 and r.json()["questions"] >= 1
    assert client.get("/api/meta").json()["workspace"]["name"] == tmp_path.name
    assert client.post("/api/workspace", json={"folder": str(tmp_path / "missing")}).status_code == 400
    empty = tmp_path / "empty"
    empty.mkdir()
    assert client.post("/api/workspace", json={"folder": str(empty)}).status_code == 400
    back = client.post("/api/workspace", json={"folder": "demo"})
    assert back.status_code == 200 and back.json()["workspace"]["chunks"] > 400


def test_the_dashboard_is_served(client):
    assert "Knapsack" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200 and client.get("/static/style.css").status_code == 200


# ---------------------------------------------------------------------------- CLI
def test_cli_corpus_compile_bench(demo_dir, capsys):
    main(["--folder", str(demo_dir), "corpus"])
    assert "chunks" in capsys.readouterr().out
    main(["--folder", str(demo_dir), "compile", "What is the default timeout of get_session() in the sessions module?", "--budget", "1500", "--show"])
    out = capsys.readouterr().out
    assert "of 1,500 tokens" in out and "### " in out
    main(["--folder", str(demo_dir), "bench", "--budget", "2000"])
    out = capsys.readouterr().out
    assert "Knapsack @ 2k" in out and "Dump everything" in out
