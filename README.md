# MedLeaf

Answers questions about blood-pressure and diabetes medicines from their FDA drug labels, and cites the passage behind every claim.

It covers 38 drugs (22 for blood pressure, 16 for diabetes), one current prescription label each from openFDA, split into 1,240 passages.

## How search was improved, and measured

40 hand-written test questions (57 drug answers) in `evals/questions.json`. A passage counts as answering a question if it is from the right drug and contains the fact asked about.

| Method | Recall@5 | Top hit right | MRR | Median time |
|---|---|---|---|---|
| Vector search (bge-small, pgvector HNSW) | 93.8% | 90.0% | 0.941 | 7 ms |
| Keyword search (Postgres full-text) | 80.0% | 55.0% | 0.669 | 2 ms |
| Hybrid (reciprocal rank fusion) | 95.4% | 87.5% | 0.926 | 9 ms |
| **Hybrid + re-ranker** (Jina turbo cross-encoder, top 30) | **98.3%** | **92.5%** | **0.958** | 1.2 s |

The re-ranker was chosen from five settings on these same 40 questions, so its lead is likely a little optimistic. Every question names a drug or drug class, which is why plain vector search is already strong.

Written answers come from an LLM on Groq that may use only the passages found, citing them as [1], [2]. `python -m evals.answers` scores them: the share of sentences a judge model finds supported by the passages (faithfulness), and the share of answers that cite a passage that really answers the question.

## How it runs

```
scripts/setup.sh                       # venv, Postgres 18 + pgvector on port 5435, download and index the labels
python -m evals.retrieval              # the table above
echo "GROQ_API_KEY=..." > .env         # optional: written answers; without it MedLeaf shows the passages
python -m evals.answers                # answer faithfulness (needs the key)
uvicorn medleaf.api:app --port 8300    # API and page
```

API: `GET /api/search?q=&method=vector|keyword|hybrid|rerank`, `POST /api/ask {"question": ...}`, `GET /api/evals`, `GET /health`.

Stack: Python, PostgreSQL 18 + pgvector, fastembed (ONNX) for embeddings and re-ranking, Groq, FastAPI.

Drug labels change; this is information from them, not medical advice.
