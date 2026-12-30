"""Serves one checkpoint with vLLM on Modal for Freefall episodes (recorder.py calls it).

    MODEL=base modal deploy scripts/freefall/modal_serve.py        (or MODEL=hf_<run>_sft, a folder on the runs volume)
    modal app stop te-freefall-model                               (when done)

A cold start takes 3-4 minutes, longer than an episode waits: before play.py, repeat GET /v1/models
with the token until it answers 200.

Costs money: one A10G while requests come in, off after 2 idle minutes, never more than one.
Needs a token file, also used as KEY_FILE by up.sh:
    (umask 077; openssl rand -hex 32 > ~/.config/tiny-eyes/freefall_model_token)
The stock model is read from the tiny-eyes-hf-cache volume, so every run uses the same copy. Thinking comes back apart from the commands."""

import os
import pathlib
import subprocess

import modal

MODEL = os.environ.get("MODEL", "base")
TOKEN = pathlib.Path.home() / ".config/tiny-eyes/freefall_model_token"
app = modal.App("te-freefall-model")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.32.0")
    .env({"MODEL": MODEL, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
secret = modal.Secret.from_dict(
    {"VLLM_API_KEY": TOKEN.read_text().strip()} if modal.is_local() else {}
)
volumes = {
    "/runs": modal.Volume.from_name("tiny-eyes-runs"),
    "/hf": modal.Volume.from_name("tiny-eyes-hf-cache"),
}


@app.function(
    image=image,
    gpu="A10G",
    volumes=volumes,
    secrets=[secret],
    max_containers=1,
    scaledown_window=120,
    timeout=3600,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(8000, startup_timeout=600)
def serve():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    path = f"/runs/{MODEL}"
    if MODEL == "base":
        path = snapshot_download("Qwen/Qwen3.5-0.8B", cache_dir="/hf", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    # The checkpoint stops only at <|endoftext|>; a chat turn ends with <|im_end|> (see box_vllm.sh).
    eos = [tok.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_end|>")]
    subprocess.Popen(
        f"vllm serve {path} --served-model-name agent --port 8000 --max-model-len 12288 --dtype bfloat16 "
        f"--gpu-memory-utilization 0.88 --reasoning-parser qwen3 --override-generation-config "
        f"'{{\"eos_token_id\": {eos}}}'",
        shell=True,
    )
