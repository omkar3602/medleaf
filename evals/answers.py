"""Scores written answers on the test questions (needs GROQ_API_KEY).

faithful    share of answer sentences that a judge model finds supported by the passages they cite
cited       share of answers that cite at least one passage
correct     share of answers that cite a passage which really answers the question (by the test set's pattern)

    python -m evals.answers
"""
import json
import re
from pathlib import Path

from medleaf.answer import ask, llm
from .retrieval import QUESTIONS

JUDGE = """For each numbered sentence, answer only "yes" if the passages fully support it, else "no". One word per line, nothing else."""


def judge(answer, sources):
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.split()) > 3]
    if not sentences:
        return None
    passages = "\n\n".join(f"[{s['n']}] {s['text']}" for s in sources)
    out = llm([{"role": "system", "content": JUDGE},
               {"role": "user", "content": f"Passages:\n{passages}\n\nSentences:\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))}])
    votes = [w.strip().lower().startswith("yes") for w in out.splitlines() if w.strip()][:len(sentences)]
    return sum(votes) / len(sentences)


if __name__ == "__main__":
    rows = []
    for q in QUESTIONS:
        a = ask(q["q"])
        if a["answer"] is None:
            raise SystemExit("Set GROQ_API_KEY in .env first.")
        good = {s["n"] for s in a["sources"] if s["drug"] in q["drugs"] and re.search(q["pattern"], s["text"], re.I)}
        rows.append({"q": q["q"], "faithful": judge(a["answer"], a["sources"]), "cited": bool(a["cited"]), "correct": bool(good & set(a["cited"]))})
        print(rows[-1], flush=True)
    f = [r["faithful"] for r in rows if r["faithful"] is not None]
    summary = {"faithful": round(sum(f) / len(f), 3), "cited": round(sum(r["cited"] for r in rows) / len(rows), 3),
               "correct": round(sum(r["correct"] for r in rows) / len(rows), 3), "questions": len(rows)}
    print(summary)
    (Path(__file__).parents[1] / "medleaf" / "answers.json").write_text(json.dumps(summary, indent=1))
