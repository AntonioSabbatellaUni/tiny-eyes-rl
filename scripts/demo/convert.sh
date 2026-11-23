#!/bin/sh
# Run inside python:3.12-slim, with /work and /models mounted from the demo directories.
set -eu
apt-get update -qq && apt-get install -y -qq --no-install-recommends git ca-certificates
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir transformers gguf sentencepiece protobuf huggingface_hub
cd /work
[ -d llama.cpp ] || git clone --depth 1 --branch b9190 https://github.com/ggml-org/llama.cpp.git llama.cpp
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-0.8B', local_dir='/work/models/base',
                  allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt'])
PY
[ -f /models/qwen3.5-0.8b-base-q8_0.gguf ] || python llama.cpp/convert_hf_to_gguf.py /work/models/base --outfile /models/qwen3.5-0.8b-base-q8_0.gguf --outtype q8_0
while [ ! -f /work/models/TRAINED_VERIFIED ]; do sleep 10; done
python llama.cpp/convert_hf_to_gguf.py /work/models/hf_pilot2_step20 --outfile /models/qwen3.5-0.8b-tiny-eyes-step40-q8_0.gguf --outtype q8_0
