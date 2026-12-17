#!/bin/bash
# Creates the venv, starts MedLeaf's own Postgres 18 (port 5435, with pgvector), then downloads and indexes the labels.
set -euo pipefail
cd "$(dirname "$0")/.."
brew list postgresql@18 >/dev/null && brew list pgvector >/dev/null
[ -d .venv ] || /opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip -q install -r requirements.lock
./scripts/db.sh start
/opt/homebrew/opt/postgresql@18/bin/createdb -h 127.0.0.1 -p 5435 -U medleaf medleaf 2>/dev/null || true
./scripts/db.sh psql -d medleaf -qc "CREATE EXTENSION IF NOT EXISTS vector"
.venv/bin/python -m medleaf.fetch && .venv/bin/python -m medleaf.index
echo "setup ok"
