from fastapi.testclient import TestClient

from medleaf.api import app
from medleaf.index import split

client = TestClient(app)


def test_split_keeps_pieces_short_and_overlapping():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    pieces = split(text, size=50, overlap=1)
    assert len(pieces) > 5 and all(len(p.split()) < 70 for p in pieces)
    assert pieces[1].startswith(pieces[0].split(". ")[-1])          # the last sentence carries over


def test_split_keeps_short_subsections_and_never_crosses_one():
    text = "7.1 Digoxin Long text here. " + "More words. " * 40 + "7.2 Cimetidine No change. 7.3 Grapefruit Juice Avoid it."
    pieces = split(text, size=60)
    assert any(p.startswith("7.3 Grapefruit") for p in pieces) and any(p.startswith("7.2 Cimetidine") for p in pieces)
    assert not any("Cimetidine" in p and "Digoxin" in p for p in pieces)


def test_search_finds_the_right_label():
    for method in ("vector", "keyword", "hybrid", "rerank"):
        found = client.get("/api/search", params={"q": "metformin lactic acidosis", "method": method}).json()
        assert any(p["drug"] == "metformin" and "lactic acidosis" in p["body"].lower() for p in found), method


def test_api_rejects_bad_input_and_answers_without_a_key():
    assert client.get("/api/search", params={"q": "x", "method": "magic"}).status_code == 400
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    a = client.post("/api/ask", json={"question": "Does spironolactone raise potassium?"}).json()
    assert a["sources"] and a["sources"][0]["drug"] == "spironolactone"


def test_unanswerable_questions_are_declined_and_answers_stream():
    a = client.post("/api/ask", json={"question": "How do I bake sourdough bread?"}).json()
    assert a["covered"] is False and a["answer"] is None
    with client.stream("POST", "/api/ask/stream", json={"question": "Can Ozempic cause pancreatitis?"}) as r:
        events = [line.split(": ", 1)[1] for line in r.iter_lines() if line.startswith("event: ")]
    assert events[0] == "sources" and events[-1] == "done"
