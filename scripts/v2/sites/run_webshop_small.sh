#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
if [[ -z "${WEBSHOP_SMALL_DATA_DIR:-}" ]]; then
  echo "Set WEBSHOP_SMALL_DATA_DIR to a persistent directory outside the repo." >&2
  exit 2
fi
DATA_DIR="$WEBSHOP_SMALL_DATA_DIR"
INDEX_DIR="$DATA_DIR/indexes_1k"
RESULTS_DIR="$REPO_ROOT/results/v2/sites/webshop-small"
mkdir -p "$DATA_DIR" "$INDEX_DIR" "$RESULTS_DIR"

cd "$REPO_ROOT"
docker build -f docker/env/Dockerfile.webshop-small -t tiny-eyes-webshop-small .
for MODE in prepare manifest group8; do
  docker run --rm \
    -v "$DATA_DIR:/opt/webshop/data" \
    -v "$INDEX_DIR:/opt/webshop/search_engine/indexes_1k" \
    -v "$RESULTS_DIR:/data/results/webshop-small" \
    tiny-eyes-webshop-small python /opt/tiny-eyes-sites/webshop_small.py "$MODE"
done
