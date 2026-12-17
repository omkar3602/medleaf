"""MedLeaf's API and page.

    uvicorn medleaf.api:app --port 8300
"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .answer import ask, stream
from .common import connect
from .search import METHODS, search

HERE = Path(__file__).parent
app = FastAPI(title="MedLeaf", description="Answers questions from FDA drug labels, with sources.")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


@app.get("/health")
def health():
    with connect() as db:
        return {"ok": True, "passages": db.execute("SELECT count(*) FROM passages").fetchone()[0]}


@app.get("/api/search")
def find(q: str, method: str = "rerank", k: int = 6):
    if method not in METHODS or not 1 <= k <= 20 or not q.strip():
        raise HTTPException(400, "method is one of vector, keyword, hybrid, rerank; k is 1 to 20")
    return [{key: p[key] for key in ("drug", "brand", "section", "version", "body")} for p in search(q, method, k)]


@app.post("/api/ask")
def answer(body: Question):
    return ask(body.question)


@app.post("/api/ask/stream")
def answer_stream(body: Question):
    return StreamingResponse(stream(body.question), media_type="text/event-stream")


@app.get("/api/evals")
def evals():
    out = json.loads((HERE / "retrieval.json").read_text())
    if (HERE / "answers.json").exists():
        out["answers"] = json.loads((HERE / "answers.json").read_text())
    with connect() as db:
        out["drugs"] = [r[0] for r in db.execute("SELECT DISTINCT drug FROM passages ORDER BY 1")]
    return out


@app.get("/")
def page():
    return FileResponse(HERE / "static" / "index.html")
