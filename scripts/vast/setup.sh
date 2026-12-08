#!/usr/bin/env bash
# Rebuild the training box from scratch (vast.ai vLLM template, Ubuntu 24.04, 1 GPU).
# No volume on the instance: everything here must be reproducible from this script.
#
#   /venv/main  vLLM 0.23.1rc (template image vastai/vllm:hy4-cuda-13.2) + verl + transformers 5.16.x   -> trainer / rollout
#   /venv/env   BrowserGym MiniWoB + Playwright Chromium    -> env HTTP workers
set -euo pipefail
# Template 765def108… moved to vastai/vllm:ergo-cuda-13.2 (Python 3.14); rent with image hy4-cuda-13.2.
/venv/main/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || {
  echo "setup: /venv/main/bin/python is not 3.12; rent with \"image\":\"vastai/vllm:hy4-cuda-13.2\"" >&2; exit 1; }
REPO=${REPO:-/workspace/tiny-eyes-rl}
VERL_SHA=453954b3cb68575803ba4ff769032dda655b8f99   # verl main, 2026-11-22
export HF_HUB_DISABLE_TELEMETRY=1

# Free the GPU: the template auto-serves a model we don't need for training. Removing
# VLLM_MODEL makes the service refuse to start on later reboots too.
supervisorctl stop vllm model-ui || true
sed -i '/^VLLM_MODEL=/d;/^MODEL_NAME=/d' /etc/environment
pkill -9 -f "VLLM::EngineCore|vllm[ ]serve" || true

# --- env venv (isolated: BrowserGym pins playwright==1.44) ---
if [ ! -d /venv/env ]; then uv venv /venv/env --python 3.12; fi
uv pip install --python /venv/env/bin/python browsergym-miniwob==0.14.3 -e "$REPO"
# playwright 1.44 --with-deps predates Ubuntu 24.04's t64 package renames: install deps by hand
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
  libnss3 libnspr4 libatk1.0-0t64 libatk-bridge2.0-0t64 libcups2t64 libdrm2 libxkbcommon0 \
  libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libpango-1.0-0 libcairo2 \
  libasound2t64 libatspi2.0-0t64 libxshmfence1 fonts-liberation > /dev/null
/venv/env/bin/playwright install chromium
if [ ! -d /opt/miniwob-plusplus ]; then
  git clone -q --filter=blob:none https://github.com/Farama-Foundation/miniwob-plusplus.git /opt/miniwob-plusplus
  git -C /opt/miniwob-plusplus checkout -q 7fd85d71a4b60325c6585396ec4f48377d049838
fi

# --- trainer venv: verl on top of the template's vLLM ---
# flash-linear-attention: Triton Gated DeltaNet kernels; without it transformers falls back to the slow
# pure-torch torch_chunk_gated_delta_rule. Base install needs only einops + transformers>=5.6.2 (torch and
# triton only come with the [cuda] extra), so the template torch/triton stay as they are; causal-conv1d is
# left out (source build, no wheel for this torch).
uv pip install --python /venv/main/bin/python "transformers>=5.16.1,<5.17" "flash-linear-attention==0.6.0" \
  "verl @ git+https://github.com/volcengine/verl@${VERL_SHA}" "TransferQueue>=0.1.12" -e "$REPO"

cat >> /etc/environment <<ENV
MINIWOB_URL=file:///opt/miniwob-plusplus/miniwob/html/miniwob/
HF_HUB_DISABLE_TELEMETRY=1
ENV
echo "setup done"
