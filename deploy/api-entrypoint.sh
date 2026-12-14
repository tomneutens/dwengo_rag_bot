#!/usr/bin/env bash
set -euo pipefail
# First start: fetch the content and build the index. Later rebuilds: POST /v1/admin/reindex
# or `docker compose exec api dwengo-rag index --sync`.
if [[ ! -e "${RAG_INDEX_DIR}/current" ]]; then
  echo "No index yet; syncing content and building one."
  dwengo-rag -v index --sync
fi
# One worker: the embedding and reranking models are loaded in-process.
exec uvicorn --factory dwengo_rag.api:app --host 0.0.0.0 --port 8064 --workers 1 \
  --proxy-headers --forwarded-allow-ips "*"
