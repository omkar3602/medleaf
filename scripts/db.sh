#!/bin/bash
# MedLeaf's own Postgres on port 5435, kept in .local/pg. It never touches the server on 5432.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${PG_BIN:-/opt/homebrew/opt/postgresql@18/bin}; D="$PWD/.local/pg"
case "${1:-}" in
  start) [ -d "$D" ] || { mkdir -p .local; "$BIN/initdb" -D "$D" -U medleaf -A trust -E UTF8 >/dev/null; }
         "$BIN/pg_ctl" -D "$D" -l "$PWD/.local/pg.log" -w \
           -o "-p 5435 -c listen_addresses=127.0.0.1 -c unix_socket_directories='' -c shared_buffers=256MB" start ;;
  stop)  "$BIN/pg_ctl" -D "$D" stop ;;
  psql)  shift; exec "$BIN/psql" -h 127.0.0.1 -p 5435 -U medleaf "$@" ;;
  *) echo "usage: $0 start|stop|psql ..."; exit 1 ;;
esac
