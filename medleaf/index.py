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


SUBHEADING = re.compile(r"(?<=[.)\]] )(?=\d{1,2}\.\d{1,2} [A-Z])")      # "... ] 5.2 Volume Depletion JARDIANCE can ..."


def split(text: str, size=180, overlap=1) -> list[str]:
    """Pieces of about `size` words that never cross one of the label's numbered sub-headings ("5.1 Lactic Acidosis"),
    start at a sentence, and repeat the `overlap` last sentences of the piece before for context."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^\d+(\.\d+)*\s+[A-Z][A-Z &]+\s", "", text)            # the section's own number and heading
    pieces = []
    for part in SUBHEADING.split(text):
        now, fresh = [], 0              # fresh: sentences in `now` not already in the piece before
        for s in re.split(r"(?<=[.;:])\s+", part.strip()):
            now.append(s); fresh += 1
            if sum(len(x.split()) for x in now) >= size:
                pieces.append(" ".join(now))
                now, fresh = now[-overlap:] if overlap else [], 0
        if fresh:
            pieces.append(" ".join(now))
    return [p for p in pieces if p]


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
