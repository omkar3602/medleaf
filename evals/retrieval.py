"""Scores each search method on the test questions.

recall@5   share of the drugs a question is about whose answering passage is in the top 5
hit@1      the first passage answers the question
MRR        1 / rank of the first answering passage

    python -m evals.retrieval
"""
import json
import re
import time
from pathlib import Path

import pandas as pd

from medleaf.common import connect
from medleaf.search import METHODS

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text())


def answers(p, q):
    return p["drug"] in q["drugs"] and re.search(q["pattern"], p["body"], re.I) is not None


def score(method, db):
    rows = []
    for q in QUESTIONS:
        t = time.perf_counter()
        found = METHODS[method](db, q["q"], 10)
        ms = (time.perf_counter() - t) * 1000
        good = [answers(p, q) for p in found]
        covered = {p["drug"] for p, g in zip(found[:5], good) if g}
        first = next((i + 1 for i, g in enumerate(good) if g), None)
        rows.append({"recall@5": len(covered) / len(q["drugs"]), "hit@1": float(good[0]) if good else 0.0,
                     "MRR": 1 / first if first else 0.0, "ms": ms})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with connect() as db:
        for m in METHODS:              # warm up the models so the first question's timing is fair
            METHODS[m](db, "warm up", 3)
        table = pd.DataFrame({m: score(m, db).agg({"recall@5": "mean", "hit@1": "mean", "MRR": "mean", "ms": "median"}) for m in METHODS}).T
    print(table.round(3).to_string())
    (Path(__file__).parents[1] / "medleaf" / "retrieval.json").write_text(table.round(3).reset_index(names="method").to_json(orient="records", indent=1))
