"""v2 demo on Modal: the models run on a Modal GPU; the browser runs here or on Modal.

Both modes reuse the existing code unchanged: `tiny_eyes.v2_model_server --engine hf` (model) and
`tiny_eyes.v2_demo` (page + BrowserGym browser). Models come from the Modal volume
`tiny-eyes-runs`, which mirrors paths under runs/ (e.g. weights/hf_v2pilot3_step10).

  # once per checkpoint: copy the weights to the volume (skips the ones already there)
  modal run scripts/v2/modal_demo.py::upload

  # MODE=model (default): one GPU endpoint per model; the browser and page run on this Mac.
  # One command does all of it: scripts/v2/modal_demo_up.sh. By hand:
  modal deploy scripts/v2/modal_demo.py          # prints https://...-model-<name>.modal.run
  TINY_EYES_MODEL_TOKEN="$(cat ~/.config/tiny-eyes/model_server_token)" PYTHONPATH=src \
    runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo --port 8093 \
    --model Base=https://<...-model-base>.modal.run/v1 \
    --model v2pilot3-Step-10=https://<...-model-v2pilot3-step-10>.modal.run/v1
  # the page then shows "Stop Modal GPUs" (= modal app stop -y tiny-eyes-v2-demo)

  # MODE=all: page, browser and models in one GPU container on Modal (open the printed URL)
  MODE=all modal deploy scripts/v2/modal_demo.py

A deployed app keeps fixed URLs and costs nothing while idle: a container starts on the first
request (~20 s) and stops after SCALEDOWN idle seconds. `modal app stop -y tiny-eyes-v2-demo`
(or the page button) ends it now; deploy again to bring it back. Env (read at deploy): MODE,
DEMO_MODELS ("NAME=runs-relative-path,..."), GPU (T4, the cheapest; the 0.8B model needs ~2 GB),
SCALEDOWN (300). The model endpoints need the bearer token from
~/.config/tiny-eyes/model_server_token (same one as the local server). The MODE=all page has no
auth: anyone with the URL can start episodes while it runs.
"""
import os
import re
import subprocess
from pathlib import Path

import modal

MODE = os.environ.get("MODE", "model")
MODELS = os.environ.get("DEMO_MODELS",
                        "Base=v2-smoke/hf,v2pilot3-Step-10=weights/hf_v2pilot3_step10")
GPU = os.environ.get("GPU", "T4")
SCALEDOWN = int(os.environ.get("SCALEDOWN", "300"))
SPECS = dict(item.split("=", 1) for item in MODELS.split(",") if item)
SETTINGS = {"MODE": MODE, "DEMO_MODELS": MODELS, "GPU": GPU, "SCALEDOWN": str(SCALEDOWN)}
VOL = "/vol"

app = modal.App("tiny-eyes-v2-demo")
runs = modal.Volume.from_name("tiny-eyes-runs", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.15.0", "torchvision==0.29.2", "transformers==5.24.0",
                         "accelerate==1.16.0", "pillow==13.0.0", "numpy==2.5.5"))
if MODE == "all":
    image = (image.uv_pip_install("browsergym-core==0.14.3", "playwright==1.44.0")
             .run_commands("playwright install --with-deps chromium"))
image = image.env({"PYTHONPATH": "/root/src", **SETTINGS})
if modal.is_local():
    image = image.add_local_dir(Path(__file__).resolve().parents[2] / "src", "/root/src")
    token = (Path.home() / ".config/tiny-eyes/model_server_token").read_text().strip()
    secrets = [modal.Secret.from_dict({"TINY_EYES_MODEL_TOKEN": token})]
else:
    secrets = []


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def model_endpoint(name: str, path: str):
    def serve():
        Path("/tmp/token").write_text(os.environ["TINY_EYES_MODEL_TOKEN"])
        subprocess.Popen(["python", "-m", "tiny_eyes.v2_model_server", "--engine", "hf",
                          "--checkpoint", f"{VOL}/{path}", "--model-name", name,
                          "--host", "0.0.0.0", "--port", "8100", "--token-file", "/tmp/token"])

    return app.function(image=image, gpu=GPU, volumes={VOL: runs}, secrets=secrets,
                        scaledown_window=SCALEDOWN, max_containers=1, timeout=3600,
                        serialized=True, name=f"model-{slug(name)}")(
        modal.concurrent(max_inputs=32)(modal.web_server(8100, startup_timeout=600)(serve)))


if MODE == "model":
    for _name, _path in SPECS.items():
        model_endpoint(_name, _path)
elif MODE == "all":
    @app.function(image=image, gpu=GPU, volumes={VOL: runs}, scaledown_window=SCALEDOWN,
                  max_containers=1, timeout=3600)
    @modal.concurrent(max_inputs=32)
    @modal.web_server(8093, startup_timeout=300)
    def demo():
        args = ["python", "-m", "tiny_eyes.v2_demo", "--host", "0.0.0.0", "--port", "8093",
                "--device", "cuda", "--trajectory-dir", f"{VOL}/v2-demo/trajectories"]
        for name, path in SPECS.items():
            args += ["--model", f"{name}={VOL}/{path}"]
        subprocess.Popen(args)
else:
    raise SystemExit(f"MODE must be model or all, not {MODE!r}")


@app.local_entrypoint()
def upload():
    """Copy each DEMO_MODELS checkpoint from runs/ to the volume, skipping those already there."""
    root = Path(__file__).resolve().parents[2] / "runs"
    for name, path in SPECS.items():
        try:
            next(iter(runs.listdir(f"{path}/config.json")))
            print(f"{name}: {path} already on the volume")
            continue
        except Exception:
            pass
        print(f"{name}: uploading runs/{path} ...")
        with runs.batch_upload() as batch:
            for f in sorted((root / path).iterdir()):
                if f.is_file() and not f.name.startswith("."):
                    batch.put_file(f, f"{path}/{f.name}")



if __name__ == "__main__":  # print the demo's --model flags for the deployed endpoints
    for _name in SPECS:
        _url = modal.Function.from_name(app.name, "model-" + slug(_name)).get_web_url()
        print(f"--model {_name}={_url}/v1", end=" ")
    print()
