"""Run the existing LoRA recipe on Modal. Serve the sealed export via MODE=model DEMO_MODELS=C=hf_<run>_sft."""
import re
import subprocess
from pathlib import Path

import modal

app = modal.App("tiny-eyes-sft")
runs = modal.Volume.from_name("tiny-eyes-runs")
cache = modal.Volume.from_name("tiny-eyes-hf-cache")
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.15.0", "torchvision==0.29.2", "transformers==5.24.0",
                         "accelerate==1.16.0", "pillow==13.0.0", "peft==0.22.0", "flash-linear-attention==0.6.0"))
if modal.is_local():
    for name in ("sft_train.py", "run_sft_box.sh"):
        image = image.add_local_file(Path(__file__).with_name(name), "/repo/scripts/v2/" + name)


@app.function(image=image, gpu="L40S", timeout=1500, volumes={"/workspace": runs, "/hf-cache": cache})
def train(run: str, data: bytes, parent: str = "", epochs: int = 1):
    """Start from A, from the stock model (parent="base"), or from `parent`, a sealed hf_<run>_sft export."""
    from huggingface_hub import snapshot_download

    if parent == "base":
        init = snapshot_download("Qwen/Qwen3.5-0.8B", cache_dir="/hf-cache", local_files_only=True)
    elif parent:
        init = f"/workspace/hf_{parent}_sft"
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=init, check=True)
    else:
        init = snapshot_download("Antonyo/tiny-eyes-v2-r12a-sft", revision="step34",
                                 cache_dir="/hf-cache", local_files_only=True)
    out = Path(f"/workspace/hf_{run}_sft")
    if out.exists():
        raise FileExistsError(out)
    path = Path("/tmp/train.jsonl")
    path.write_bytes(data)
    subprocess.run(["python", "/repo/scripts/v2/sft_train.py", "--audit-only", "--init", init,
                    "--data", str(path), "--max-len", "12288"], check=True)
    subprocess.run(["env", "REPO=/repo", "PY=python", "bash", "/repo/scripts/v2/run_sft_box.sh",
                    run, str(path), init, "--max-len", "12288", "--epochs", str(epochs)], check=True)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=out, check=True)
    runs.commit()
    return out.name


@app.local_entrypoint()
def main(run: str, data: str, parent: str = "", epochs: int = 1):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run) or not re.fullmatch(r"[A-Za-z0-9_-]*", parent):
        raise ValueError("Use simple run names")
    print(train.remote(run, Path(data).read_bytes(), parent, epochs))
