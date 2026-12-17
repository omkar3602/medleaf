"""Four ways to find passages for a question, from plainest to best:

vector     nearest passages by meaning (bge-small embeddings, pgvector HNSW)
keyword    PostgreSQL full-text ranking, drug names weighted higher
hybrid     both lists merged with reciprocal rank fusion
rerank     hybrid's top 30, re-scored by a cross-encoder that reads question and passage together
"""
from functools import cache

import re

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from .common import connect
from .index import EMBED

RERANKER = "jinaai/jina-reranker-v1-turbo-en"
# Below this re-ranker score for the best passage, the labels are taken not to cover the question.
# Chosen on the 40 dev questions and 8 dev unanswerable ones; tested on held-out sets in evals/retrieval.py.
COVERED = -0.9
COLS = "id, drug, brand, section, version, set_id, body"


@cache
def embedder():
    return TextEmbedding(EMBED)


@cache
def reranker():
    return TextCrossEncoder(RERANKER)


_NAMES = {}


def named_drugs(db, q) -> list[str]:
    """Drugs the question names, by generic or brand name ("Ozempic" -> semaglutide). Empty when it names none."""
    if not _NAMES:
        for drug, brand in db.execute("SELECT DISTINCT drug, brand FROM passages"):
            for n in {drug, drug.split()[0], brand or "", (brand or "").split(" ")[0]}:
                if len(n) > 3 and n.lower() != "insulin":
                    _NAMES.setdefault(n.lower(), set()).add(drug)
            _NAMES.setdefault(drug.lower(), set()).add(drug)
    ql = q.lower()
    return sorted({d for n, ds in _NAMES.items() if re.search(rf"\b{re.escape(n)}\b", ql) for d in ds})


def _where(db, q, filtered):
    names = named_drugs(db, q) if filtered else []
    return ("AND drug = ANY(%s)", [names]) if names else ("", [])


def _rows(db, sql, args):
    return [dict(zip(COLS.split(", "), r)) for r in db.execute(sql, args).fetchall()]


def vector(db, q, k=10, filtered=False):
    v = next(embedder().query_embed(q))
    w, a = _where(db, q, filtered)
    return _rows(db, f"SELECT {COLS} FROM passages WHERE true {w} ORDER BY embedding <=> %s LIMIT %s", (*a, v, k))


def keyword(db, q, k=10, filtered=False):
    # OR the words together: a question rarely shares every word with its answer.
    w, a = _where(db, q, filtered)
    return _rows(db, f"""SELECT {COLS} FROM passages, CAST(replace(plainto_tsquery('english', %s)::text, '&', '|') AS tsquery) AS q
                         WHERE words @@ q {w} ORDER BY ts_rank_cd(words, q) DESC LIMIT %s""", (q, *a, k))


def hybrid(db, q, k=10, pool=30, c=60, filtered=False):
    score, seen = {}, {}
    for found in (vector(db, q, pool, filtered), keyword(db, q, pool, filtered)):
        for rank, p in enumerate(found):
            score[p["id"]] = score.get(p["id"], 0) + 1 / (c + rank + 1)
            seen[p["id"]] = p
    return [seen[i] for i in sorted(score, key=score.get, reverse=True)[:k]]


def rerank(db, q, k=10, pool=15, filtered=False):
    found = hybrid(db, q, pool, filtered=filtered)
    s = np.array(list(reranker().rerank(q, [f"{p['drug']} ({p['brand']}), {p['section']}: {p['body']}" for p in found])))
    return [found[i] | {"score": float(s[i])} for i in np.argsort(-s)[:k]]


METHODS = {"vector": vector, "keyword": keyword, "hybrid": hybrid, "rerank": rerank,
           "vector+filter": lambda db, q, k=10: vector(db, q, k, True), "rerank+filter": lambda db, q, k=10: rerank(db, q, k, filtered=True)}


def search(q, method="rerank", k=6):
    with connect() as db:
        return METHODS[method](db, q, k)
