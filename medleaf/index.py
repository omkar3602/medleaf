"""Splits each label into passages of about 180 words within one section, embeds them, and stores them for both kinds of search.

    python -m medleaf.index
"""
import json
import re
from pathlib import Path

from fastembed import TextEmbedding

from .common import SECTIONS, connect

LABELS = Path(__file__).parents[1] / ".local" / "labels"
EMBED = "BAAI/bge-small-en-v1.5"
SCHEMA = """
DROP TABLE IF EXISTS passages;
CREATE TABLE passages (
    id serial PRIMARY KEY, drug text NOT NULL, brand text, grp text, section text NOT NULL, set_id text, version text,
    body text NOT NULL, embedding vector(384) NOT NULL,
    words tsvector GENERATED ALWAYS AS (setweight(to_tsvector('english', drug), 'A') || to_tsvector('english', body)) STORED);
CREATE INDEX ON passages USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON passages USING gin (words);
"""


def split(text: str, size=180, overlap=30) -> list[str]:
    """Sentence-aligned pieces of about `size` words, each starting with the last `overlap` words of the one before."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^\d+(\.\d+)*\s+[A-Z][A-Z &]+\s", "", text)            # the label's own section number and heading
    sentences, pieces, now = re.split(r"(?<=[.;:])\s+", text), [], []
    for s in sentences:
        now += s.split()
        if len(now) >= size:
            pieces.append(" ".join(now))
            now = now[-overlap:]
    if len(now) > overlap or not pieces:
        pieces.append(" ".join(now))
    return pieces


def passages():
    for f in sorted(LABELS.glob("*.json")):
        d = json.loads(f.read_text())
        brand = (d["openfda"].get("brand_name") or [""])[0]
        for key, name in SECTIONS.items():
            for piece in split(" ".join(d.get(key, []))):
                if len(piece.split()) >= 8:
                    yield {"drug": d["medleaf_drug"], "brand": brand, "grp": d["medleaf_group"], "section": name,
                           "set_id": d.get("set_id"), "version": d.get("effective_time"), "body": piece}


def text_for_embedding(p):
    return f"{p['drug']} ({p['brand']}), {p['section']}: {p['body']}"


def main():
    rows = list(passages())
    vectors = TextEmbedding(EMBED).embed([text_for_embedding(p) for p in rows], batch_size=64)
    with connect() as db:
        db.execute(SCHEMA)
        with db.cursor().copy("COPY passages (drug, brand, grp, section, set_id, version, body, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["text"] * 7 + ["vector"])
            for p, v in zip(rows, vectors):
                copy.write_row([p["drug"], p["brand"], p["grp"], p["section"], p["set_id"], p["version"], p["body"], v])
    print(len(rows), "passages")


if __name__ == "__main__":
    main()
