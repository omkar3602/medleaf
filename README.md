# MedLeaf

Answers questions about blood-pressure, diabetes, cholesterol and blood-thinning medicines from their FDA drug labels, and cites the passage behind every claim.

It covers 48 drugs (blood pressure, diabetes, cholesterol and blood thinners), one current prescription label each from openFDA, split into 2,183 passages. Passages follow the label's own numbered sub-headings ("5.1 Lactic Acidosis"), so a passage never mixes two topics.

![MedLeaf answering a question about metformin with cited label passages](docs/search.png)

## Architecture

```mermaid
flowchart LR
  FDA["openFDA drug labels<br>48 drugs"] --> FE[fetch] --> IX["index<br>split on sub-headings<br>bge-small embeddings"]
  IX --> PG[("Postgres 18<br>pgvector HNSW + full-text")]
  Q[Question] --> S["search<br>vector + keyword<br>reciprocal rank fusion"]
  PG --> S --> RR["Jina re-ranker<br>top 15"]
  RR -->|best score below cut-off| NO["#quot;The labels don't cover this#quot;"]
  RR --> LLM["Groq LLM<br>answer only from passages, cite [n]"]
  LLM -->|server-sent events| UI["FastAPI page"]
  EV["evals: dev, held-out,<br>unanswerable"] -.measures.-> S & RR
```

## How search was chosen, and measured

Two question sets, each answer checked against the label passages (`evals/`):

- **dev**: 40 questions used while choosing settings; each names a drug or drug class.
- **held-out**: 20 harder questions that don't name a drug ("which pills can cause a dry cough?"), written afterwards and never used to choose anything.

| Method | Recall@5, dev | Recall@5, held-out | Top hit right, held-out | Median time |
|---|---|---|---|---|
| Vector search (bge-small, pgvector HNSW) | 96.2% | **71.1%** | 70% | 8 ms |
| Keyword search (Postgres full-text) | 80.6% | 36.1% | 35% | 3 ms |
| Hybrid (reciprocal rank fusion) | 96.2% | 61.3% | 65% | 10 ms |
| **Hybrid + re-ranker** (Jina turbo, top 15), used | **96.9%** | 67.6% | **80%** | 0.5 s |

Recall@5 is the share of the drugs a question is about (up to 5) whose answer is in the top 5.

What made the difference:
- Splitting on the labels' sub-headings raised plain vector search's dev recall from 93.8% to 96.2% (and top-hit accuracy from 90% to 95%), more than any search change did.
- The re-ranker puts the right passage first more often on unseen questions (80% vs 70%) but finds fewer of the drugs for class questions. Re-ranking 15 candidates instead of 30 halved its time with no loss.
- Restricting search to drugs the question names ("Ozempic" -> semaglutide) changed nothing measurable; showing one passage per drug first didn't help on dev, so it isn't used.

**Declining questions the labels don't cover.** If the re-ranker's best score is below a cut-off (chosen on the dev questions and 8 off-topic ones), MedLeaf says the labels don't cover the question. On held-out questions it kept 95% of answerable ones and declined 6 of 7 unanswerable ones.

Written answers come from an LLM on Groq that may use only the passages found, citing them as [1], [2], and stream to the page as they're written. `python -m evals.answers` scores them: the share of sentences a judge model finds supported by the passages (faithfulness), and the share of answers that cite a passage that really answers the question.

## How it runs

```
scripts/setup.sh                       # venv, Postgres 18 + pgvector on port 5435, download and index the labels
python -m evals.retrieval              # the tables above
python -m medleaf.fetch --refresh && python -m medleaf.index   # pick up newer versions of the labels
echo "GROQ_API_KEY=..." > .env         # optional: written answers; without it MedLeaf shows the passages
python -m evals.answers                # answer faithfulness (needs the key)
uvicorn medleaf.api:app --port 8300    # API and page
```

API: `GET /api/search?q=&method=vector|keyword|hybrid|rerank|rerank+filter`, `POST /api/ask {"question": ...}`, `POST /api/ask/stream` (server-sent events), `GET /api/evals`, `GET /health`.

Stack: Python, PostgreSQL 18 + pgvector, fastembed (ONNX) for embeddings and re-ranking, Groq, FastAPI.

Drug labels change; this is information from them, not medical advice.
