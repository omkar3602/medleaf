"""Scores each search method on two question sets, and the "not covered" cut-off.

dev        the 40 questions used while choosing settings (they name a drug or drug class)
held-out   20 harder questions that don't name a drug, written afterwards and never used to choose anything

recall@5   share of the drugs a question is about (at most 5) whose answering passage is in the top 5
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
from medleaf.search import COVERED, METHODS, rerank

HERE = Path(__file__).parent
QUESTIONS = json.loads((HERE / "questions.json").read_text())
HELDOUT = json.loads((HERE / "heldout.json").read_text())
UNANSWERABLE = json.loads((HERE / "unanswerable.json").read_text())


def answers(p, q):
    return p["drug"] in q["drugs"] and re.search(q["pattern"], p["body"], re.I) is not None


def score(method, db, questions):
    rows = []
    for q in questions:
        t = time.perf_counter()
        found = METHODS[method](db, q["q"], 10)
        ms = (time.perf_counter() - t) * 1000
        good = [answers(p, q) for p in found]
        covered = {p["drug"] for p, g in zip(found[:5], good) if g}
        first = next((i + 1 for i, g in enumerate(good) if g), None)
        rows.append({"recall@5": len(covered) / min(len(q["drugs"]), 5), "hit@1": float(good[0]) if good else 0.0,
                     "MRR": 1 / first if first else 0.0, "ms": ms})
    return pd.DataFrame(rows).agg({"recall@5": "mean", "hit@1": "mean", "MRR": "mean", "ms": "median"})


def refusal(db, answerable, unanswerable):
    """Share of answerable questions kept, and of unanswerable ones declined, at the COVERED cut-off."""
    top = lambda q: rerank(db, q, 1)[0]["score"]          # noqa: E731
    return {"answerable_kept": sum(top(q["q"]) >= COVERED for q in answerable) / len(answerable),
            "unanswerable_declined": sum(top(q) < COVERED for q in unanswerable) / len(unanswerable)}


if __name__ == "__main__":
    out = {}
    with connect() as db:
        for m in METHODS:              # warm up the models so the first question's timing is fair
            METHODS[m](db, "warm up", 3)
        for name, qs in (("dev", QUESTIONS), ("held-out", HELDOUT)):
            table = pd.DataFrame({m: score(m, db, qs) for m in METHODS}).T
            print(f"\n{name} ({len(qs)} questions)\n" + table.round(3).to_string())
            out[name] = table.round(3).reset_index(names="method").to_dict(orient="records")
        out["refusal"] = {"dev": refusal(db, QUESTIONS, UNANSWERABLE["dev"]), "held-out": refusal(db, HELDOUT, UNANSWERABLE["test"])}
    print("\nnot-covered cut-off", json.dumps(out["refusal"]))
    (Path(__file__).parents[1] / "medleaf" / "retrieval.json").write_text(json.dumps(out, indent=1))
