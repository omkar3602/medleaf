from fastapi.testclient import TestClient

from medleaf.api import app
from medleaf.index import split

client = TestClient(app)


def test_split_keeps_pieces_short_and_overlapping():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    pieces = split(text, size=50, overlap=10)
    assert len(pieces) > 5 and all(len(p.split()) < 70 for p in pieces)
    assert pieces[0].split()[-10:] == pieces[1].split()[:10]


def test_search_finds_the_right_label():
    for method in ("vector", "keyword", "hybrid", "rerank"):
        found = client.get("/api/search", params={"q": "metformin lactic acidosis", "method": method}).json()
        assert any(p["drug"] == "metformin" and "lactic acidosis" in p["body"].lower() for p in found), method


def test_api_rejects_bad_input_and_answers_without_a_key():
    assert client.get("/api/search", params={"q": "x", "method": "magic"}).status_code == 400
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    a = client.post("/api/ask", json={"question": "Does spironolactone raise potassium?"}).json()
    assert a["sources"] and a["sources"][0]["drug"] == "spironolactone"
