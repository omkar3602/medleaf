"""Four ways to find passages for a question, from plainest to best:

vector     nearest passages by meaning (bge-small embeddings, pgvector HNSW)
keyword    PostgreSQL full-text ranking, drug names weighted higher
hybrid     both lists merged with reciprocal rank fusion
rerank     hybrid's top 30, re-scored by a cross-encoder that reads question and passage together
"""
from functools import cache

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from .common import connect
from .index import EMBED

RERANKER = "jinaai/jina-reranker-v1-turbo-en"
COLS = "id, drug, brand, section, version, set_id, body"


@cache
def embedder():
    return TextEmbedding(EMBED)


@cache
def reranker():
    return TextCrossEncoder(RERANKER)


def _rows(db, sql, args):
    return [dict(zip(COLS.split(", "), r)) for r in db.execute(sql, args).fetchall()]


def vector(db, q, k=10):
    v = next(embedder().query_embed(q))
    return _rows(db, f"SELECT {COLS} FROM passages ORDER BY embedding <=> %s LIMIT %s", (v, k))


def keyword(db, q, k=10):
    # OR the words together: a question rarely shares every word with its answer.
    return _rows(db, f"""SELECT {COLS} FROM passages, CAST(replace(plainto_tsquery('english', %s)::text, '&', '|') AS tsquery) AS q
                         WHERE words @@ q ORDER BY ts_rank_cd(words, q) DESC LIMIT %s""", (q, k))


def hybrid(db, q, k=10, pool=30, c=60):
    score, seen = {}, {}
    for found in (vector(db, q, pool), keyword(db, q, pool)):
        for rank, p in enumerate(found):
            score[p["id"]] = score.get(p["id"], 0) + 1 / (c + rank + 1)
            seen[p["id"]] = p
    return [seen[i] for i in sorted(score, key=score.get, reverse=True)[:k]]


def rerank(db, q, k=10, pool=30):
    found = hybrid(db, q, pool)
    s = np.array(list(reranker().rerank(q, [f"{p['drug']} ({p['brand']}), {p['section']}: {p['body']}" for p in found])))
    return [found[i] | {"score": float(s[i])} for i in np.argsort(-s)[:k]]


METHODS = {"vector": vector, "keyword": keyword, "hybrid": hybrid, "rerank": rerank}


def search(q, method="rerank", k=6):
    with connect() as db:
        return METHODS[method](db, q, k)
