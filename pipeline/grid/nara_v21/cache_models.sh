#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
# Run on a network-enabled host with access to the shared caches; never launch pulls during production.
: "${OLLAMA_HOST:=127.0.0.1:11434}"; export OLLAMA_HOST
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ['BAAI/bge-m3','intfloat/multilingual-e5-base','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2']:
    snapshot_download(repo_id=m)
PY
while IFS= read -r model; do ollama pull "$model"; done < <(python -c 'import json;print(*json.load(open("config.json"))["models"],sep="\n")')
