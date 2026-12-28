#!/usr/bin/env bash
# Provision the WebShop Small synthetic server on a box without Docker, following
# docker/env/Dockerfile.webshop-small (pinned upstream revision and dataset checksums).
set -euo pipefail
ROOT=/opt/webshop
VENV=/venv/webshop
MARKER=/workspace/.webshop_ok   # idempotent: done once per box
REPO=$(cd "$(dirname "$0")/../.." && pwd)
fix_app() {
  # Upstream debug print of every session on each purchase: with parallel episodes it fails while another session
  # starts ("dictionary changed size during iteration") and the purchase answers HTTP 500.
  sed -i 's/^\( *\)print(user_sessions)$/\1pass/' "$ROOT/web_agent_site/app.py"
  if grep -q 'print(user_sessions)' "$ROOT/web_agent_site/app.py"; then echo "WebShop debug print still there" >&2; exit 1; fi
}
[ -f "$MARKER" ] && { fix_app; echo "WebShop venv already provisioned ($MARKER)"; exit 0; }
command -v uv >/dev/null || { echo 'uv is required (scripts/vast/setup.sh installs it).' >&2; exit 1; }
# The JDK (not only a JRE) as in the Dockerfile: pyjnius may need its headers.
if ! dpkg -s openjdk-17-jdk-headless >/dev/null 2>&1; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends openjdk-17-jdk-headless build-essential git curl
fi
JAVA_HOME=/usr/lib/jvm/java-17-openjdk-$(dpkg --print-architecture)
export JAVA_HOME
uv python install 3.8.20
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.8.20
uv pip install --python "$VENV/bin/python" --upgrade 'pip<24.1' 'setuptools<68' wheel
uv pip install --python "$VENV/bin/python" -r "$REPO/docker/env/webshop-small-requirements.txt"
uv pip install --python "$VENV/bin/python" --no-deps \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.3.0/en_core_web_sm-3.3.0-py3-none-any.whl
uv pip install --python "$VENV/bin/python" 'pydantic==1.10.13'
if [ ! -f "$ROOT/web_agent_site/app.py" ]; then
  git clone -q https://github.com/princeton-nlp/WebShop.git "$ROOT"
  git -C "$ROOT" checkout --detach 64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd
  rm -rf "$ROOT/.git"
fi
fix_app
mkdir -p "$ROOT/data"
cd "$ROOT/data"
BASE=https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453
curl -fL --retry 3 -o items_shuffle_1000.json "$BASE/items_shuffle_1000.json"
curl -fL --retry 3 -o items_ins_v2_1000.json "$BASE/items_ins_v2_1000.json"
curl -fL --retry 3 -o items_human_ins.json "$BASE/items_human_ins.json"
printf '%s  %s\n' \
  30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269 items_shuffle_1000.json \
  f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f items_ins_v2_1000.json \
  cf78667548a71786e1d9049c24b802e48e1084ad4bb021cae56ce1f6d96954a3 items_human_ins.json | sha256sum -c -
cd "$ROOT/search_engine"
mkdir -p resources resources_100 resources_1k resources_100k indexes
"$VENV/bin/python" convert_product_file_format.py
"$VENV/bin/python" -m pyserini.index.lucene --collection JsonCollection --input resources --index indexes \
  --generator DefaultLuceneDocumentGenerator --threads 1 --storePositions --storeDocvectors --storeRaw
rm -rf resources resources_100 resources_1k resources_100k
touch "$MARKER"
printf 'WebShop venv ready: %s (app root %s)\n' "$VENV" "$ROOT"
