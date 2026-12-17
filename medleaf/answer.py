"""Writes an answer from the passages search found, citing them by number. Uses Groq (OpenAI-compatible API).

With no GROQ_API_KEY in .env it returns the passages and no written answer, so search still works.
"""
import os
import re
from pathlib import Path

import httpx
from dotenv import load_dotenv

from .search import search

load_dotenv(Path(__file__).parents[1] / ".env")
URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
SYSTEM = """You answer questions about US prescription drug labels, using only the numbered label passages given.
Cite every claim with the passage number in square brackets, like [2]. If the passages don't answer the question,
say that the labels provided don't cover it. Don't add facts from outside the passages. Be brief: at most five sentences.
This is information from drug labels, not medical advice."""


def dailymed(set_id):
    return f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={set_id}" if set_id else None


def sources(found):
    return [{"n": i + 1, "drug": p["drug"], "brand": p["brand"], "section": p["section"], "label_date": p["version"],
             "link": dailymed(p["set_id"]), "text": p["body"]} for i, p in enumerate(found)]


def llm(messages, temperature=0.0):
    key = os.getenv("GROQ_API_KEY")
    r = httpx.post(URL, headers={"Authorization": f"Bearer {key}"}, timeout=60,
                   json={"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": 400})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def ask(question: str, k=6) -> dict:
    src = sources(search(question, "rerank", k))
    if not os.getenv("GROQ_API_KEY"):
        return {"answer": None, "note": "No Groq key set, so here are the passages that answer it best.", "sources": src}
    context = "\n\n".join(f"[{s['n']}] {s['drug']} ({s['brand']}), {s['section']}: {s['text']}" for s in src)
    text = llm([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}])
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(src)})
    return {"answer": text, "cited": cited, "model": MODEL, "sources": src}
