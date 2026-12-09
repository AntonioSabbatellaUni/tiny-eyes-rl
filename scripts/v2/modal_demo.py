"""v2 demo on Modal: the models run on a Modal GPU; the browser runs here or on Modal.

The demo modes reuse the existing code: scripts/v2/box_vllm.sh `serve` (model, vllm) and
`tiny_eyes.v2_demo` (page + BrowserGym browser). Models come from the Modal volume
`tiny-eyes-runs`, which mirrors paths under runs/ (e.g. weights/hf_v2pilot3_step10).

  # once per checkpoint: copy the weights to the volume (skips the ones already there)
  modal run scripts/v2/modal_demo.py::upload

  # MODE=model (default): one GPU container (A10G) with one vLLM server per model behind a router;
  # the browser and page run here.
  # One command does all of it: scripts/v2/modal_demo_up.sh. By hand:
  modal deploy scripts/v2/modal_demo.py
  TINY_EYES_MODEL_TOKEN="$(cat ~/.config/tiny-eyes/model_server_token)" PYTHONPATH=src \
    runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo --port 8093 \
    $(~/.local/share/uv/tools/modal/bin/python scripts/v2/modal_demo.py)  # --model NAME=URL flags
  # the page then shows "Stop Modal GPUs" (= modal app stop -y tiny-eyes-v2-demo)

  # MODE=all: page, browser and models in one GPU container on Modal (open the printed URL)
  MODE=all modal deploy scripts/v2/modal_demo.py

  # MODE=vllm: benchmark one checkpoint on an L4 (override with GPU=A10G).
  MODE=vllm PILOT_INIT_MODEL=Antonyo/tiny-eyes-v2-v2pilot4-fast10@step10 \
    modal deploy scripts/v2/modal_demo.py
  modal app stop -y tiny-eyes-v2-vllm

Benchmark mode downloads the Hugging Face repo[@revision] into the tiny-eyes-hf-cache
volume. Private repos use ~/.config/tiny-eyes/hf_write_token. The default checkpoint
is Qwen/Qwen3.5-0.8B.

For benchmarks, append /v1 to the vllm URL printed by deploy and pass it as --model-url.
Warm up the endpoint before running clients with short model-discovery timeouts:
  curl --fail --max-time 600 "${MODEL_URL%/v1}/health"
Export TINY_EYES_MODEL_TOKEN from the token file below.

A deployed app keeps fixed URLs and costs nothing while idle: a container starts on the first
request (MODE=model: ~7 min while the vLLM servers start) and stops after SCALEDOWN idle seconds. `modal app stop -y tiny-eyes-v2-demo`
(or the page button) ends it now; deploy again to bring it back. Env (read at deploy): MODE,
DEMO_MODELS ("NAME=runs-relative-path,..."), GPU (A10G for model; T4 for all), SCALEDOWN (600 for model, else 60). The model endpoints need the bearer token from
~/.config/tiny-eyes/model_server_token (same one as the local server). The MODE=all page has no
auth: anyone with the URL can start episodes while it runs.
"""
import os
import re
import subprocess
from pathlib import Path

import modal

MODE = os.environ.get("MODE", "model")
MODELS = os.environ.get(
    "DEMO_MODELS",
    "Base=v2-smoke/hf,v2pilot3-Step-10=weights/hf_v2pilot3_step10",
)
GPU = os.environ.get("GPU", {"vllm": "L4", "model": "A10G"}.get(MODE, "T4"))
SCALEDOWN = int(os.environ.get("SCALEDOWN", "600" if MODE == "model" else "60"))  # demo: 10 idle min
VLLM_MAX_LEN = os.environ.get("PILOT_VLLM_MAX_LEN", "16384")  # read at deploy time; box_vllm.sh MAX_LEN
SPECS = dict(item.split("=", 1) for item in MODELS.split(",") if item)
SETTINGS = {"MODE": MODE, "DEMO_MODELS": MODELS, "GPU": GPU, "SCALEDOWN": str(SCALEDOWN),
            "PILOT_VLLM_MAX_LEN": VLLM_MAX_LEN}
VOL = "/vol"
HF_CACHE = "/hf-cache"
BASE_REPO = "Qwen/Qwen3.5-0.8B"
HF_MODEL = os.environ.get("PILOT_INIT_MODEL", BASE_REPO)

app = modal.App(os.environ.get("APP_NAME", "tiny-eyes-v2-vllm") if MODE == "vllm" else "tiny-eyes-v2-demo")
runs = modal.Volume.from_name("tiny-eyes-runs", create_if_missing=True)
if MODE in ("model", "vllm"):
    hf_cache = modal.Volume.from_name("tiny-eyes-hf-cache", create_if_missing=True)
    image = (modal.Image.debian_slim(python_version="3.12")
             .uv_pip_install("vllm==0.32.0")  # no nvcc in this image: FlashInfer sampler off below
             .env({**SETTINGS, "PILOT_INIT_MODEL": HF_MODEL, "VLLM_USE_FLASHINFER_SAMPLER": "0"}))
    if modal.is_local():
        image = image.add_local_file(Path(__file__).with_name("box_vllm.sh"), "/root/box_vllm.sh")
else:
    image = (modal.Image.debian_slim(python_version="3.12")
             .uv_pip_install("torch==2.15.0", "torchvision==0.29.2", "transformers==5.24.0",
                             "accelerate==1.16.0", "pillow==13.0.0", "numpy==2.5.5"))
    image = (image.uv_pip_install("browsergym-core==0.14.3", "playwright==1.44.0")
             .run_commands("playwright install --with-deps chromium"))
    image = image.env({"PYTHONPATH": "/root/src", **SETTINGS})
    if modal.is_local():
        image = image.add_local_dir(Path(__file__).resolve().parents[2] / "src", "/root/src")
token = ""
if modal.is_local():
    token = (Path.home() / ".config/tiny-eyes/model_server_token").read_text().strip()
# The secret object must exist on both sides (the container matches objects by position); its
# value is only read locally at deploy and reaches the container as an env var.
secrets = [modal.Secret.from_dict({"TINY_EYES_MODEL_TOKEN": token})]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


PORTS = {slug(name): 8101 + i for i, name in enumerate(SPECS)}  # one model server per checkpoint


def route(port_of: dict, upstream_ready):
    """Tiny router on :8100: /<model-slug>/<path> -> 127.0.0.1:<that model's port>/<path>."""
    import json
    import urllib.error
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Router(BaseHTTPRequestHandler):
        def forward(self):
            key, _, rest = self.path.lstrip("/").partition("/")
            if key == "health":
                return self.reply(200, json.dumps({"models": sorted(port_of)}).encode(),
                                  "application/json")
            if key not in port_of:
                return self.reply(404, b'{"error": "unknown model"}', "application/json")
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) or None
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() in ("authorization", "content-type")}
            req = urllib.request.Request(f"http://127.0.0.1:{port_of[key]}/{rest}", data=body,
                                         headers=headers, method=self.command)
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    self.reply(r.status, r.read(), r.headers.get("Content-Type"))
            except urllib.error.HTTPError as e:
                self.reply(e.code, e.read(), e.headers.get("Content-Type"))
            except urllib.error.URLError as e:  # backend down: answer instead of dropping
                self.reply(502, json.dumps({"error": str(e.reason)}).encode(), "application/json")

        def reply(self, code, data, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype or "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = forward

        def log_message(self, *args):
            pass

    upstream_ready()
    ThreadingHTTPServer(("0.0.0.0", 8100), Router).serve_forever()


def with_preprocessor(path: Path) -> Path:
    """vLLM needs preprocessor_config.json; borrow the base repo's when a checkpoint lacks it."""
    import shutil
    from tempfile import mkdtemp

    from huggingface_hub import hf_hub_download

    if (path / "preprocessor_config.json").exists():
        return path
    base_config = hf_hub_download(BASE_REPO, "preprocessor_config.json", cache_dir=HF_CACHE)
    checkpoint = Path(mkdtemp(prefix="checkpoint-"))
    for file in path.iterdir():
        (checkpoint / file.name).symlink_to(file)
    shutil.copyfile(base_config, checkpoint / "preprocessor_config.json")
    return checkpoint


def vllm_env(**extra) -> dict:
    api_key = os.environ["TINY_EYES_MODEL_TOKEN"]
    if not api_key:
        raise RuntimeError("The model bearer token is empty")
    # vLLM's environment equivalent of --api-key keeps the key out of argv and CLI logs.
    return dict(os.environ, VLLM_API_KEY=api_key, VLLM="vllm", PY="python3", MAX_LEN=VLLM_MAX_LEN,
                **extra)


def wait_for_models(ports=PORTS.values(), proc=None):
    import time
    import urllib.request
    for port in ports:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                if proc is not None and proc.poll() is not None:
                    raise RuntimeError(f"model server on :{port} exited with {proc.returncode}")
                time.sleep(1)
        else:
            raise RuntimeError(f"model server on :{port} not healthy after 600 tries")


if MODE == "model":
    # All checkpoints in one GPU container, one vLLM server each (served as the demo NAME the client
    # sends), sharing the GPU memory: they answer in parallel and the GPU is billed once. Modal
    # starts it on the first request and stops it after SCALEDOWN.
    @app.function(image=image, gpu=GPU, volumes={VOL: runs, HF_CACHE: hf_cache}, secrets=secrets,
                  scaledown_window=SCALEDOWN, max_containers=1, timeout=3600)
    @modal.concurrent(max_inputs=64)
    @modal.web_server(8100, startup_timeout=1200)  # vLLM servers start one after another
    def models():
        import threading
        util = f"{0.85 / len(SPECS):.2f}"

        def start_models():  # one at a time: vLLM's startup memory check fails if they overlap
            try:
                for (name, path), port in zip(SPECS.items(), PORTS.values()):
                    proc = subprocess.Popen(["bash", "/root/box_vllm.sh", "serve",
                                             str(with_preprocessor(Path(VOL, path))), name, util],
                                            env=vllm_env(VLLM_HOST="127.0.0.1", PORT=str(port)))
                    wait_for_models([port], proc)
            except Exception:
                import traceback
                traceback.print_exc()
                os._exit(1)  # fail the container now instead of at Modal's startup timeout

        threading.Thread(target=route, args=(PORTS, start_models), daemon=True).start()
elif MODE == "vllm":
    hf_token = ""
    if modal.is_local():
        token_file = Path.home() / ".config/tiny-eyes/hf_write_token"
        if token_file.is_file():
            hf_token = token_file.read_text().strip()
    hf_secret = modal.Secret.from_dict({"HF_TOKEN": hf_token})

    @app.function(image=image, gpu=GPU, volumes={HF_CACHE: hf_cache},
                  secrets=[*secrets, hf_secret],
                  scaledown_window=SCALEDOWN, max_containers=1, timeout=3600)
    @modal.concurrent(max_inputs=64)
    @modal.web_server(8100, startup_timeout=1500)  # a 35B teacher downloads and loads slowly
    def vllm():
        from huggingface_hub import snapshot_download

        repo, _, revision = HF_MODEL.partition("@")
        env = vllm_env(VLLM_HOST="0.0.0.0", PORT="8100")
        path = with_preprocessor(
            Path(snapshot_download(repo, revision=revision or None, cache_dir=HF_CACHE)))
        hf_cache.commit()
        subprocess.Popen(["bash", "/root/box_vllm.sh", "serve", str(path), HF_MODEL], env=env)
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
    raise SystemExit(f"MODE must be model, vllm or all, not {MODE!r}")


@app.local_entrypoint()
def upload():
    """Copy each DEMO_MODELS checkpoint from runs/ to the volume, skipping those already there."""
    if MODE == "vllm":
        raise SystemExit("MODE=vllm downloads its checkpoint from Hugging Face")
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




if __name__ == "__main__":  # print the deployed endpoint for callers
    if MODE == "vllm":
        _url = modal.Function.from_name(app.name, "vllm").get_web_url()
        print(f"{_url}/v1")
    else:
        _url = modal.Function.from_name(app.name, "models").get_web_url()
        print(" ".join(f"--model {name}={_url}/{slug(name)}/v1" for name in SPECS))
