"""v2 viewer: stdlib HTTP + SSE, free URL + goal, BrowserGym observation.

Run locally on the M5:
    python -m tiny_eyes.v2_demo --port 8093 --model qwen3.5-0.8b=runs/v2-smoke/hf

The v1 Mirage demo (tiny_eyes.demo.server, port 8090) is separate and unchanged.
Local-checkpoint episodes share one worker thread (Playwright's sync API must stay on one thread)
and run one at a time; endpoint-model episodes run side by side, one process each. The HTTP
handler only streams events. Stop takes effect before the next action or model call.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from tiny_eyes.v2_demo.episode import EpisodeConfig, run_free_url
from tiny_eyes.v2_demo.generate import HFGenerator, OpenAIGenerator

DEFAULT_MODEL = "qwen3.5-0.8b=runs/v2-smoke/hf"
DEFAULT_TRAJECTORY_DIR = "runs/v2-demo/trajectories"
MODAL_APP = "tiny-eyes-v2-demo"  # the app in scripts/v2/modal_demo.py
MODAL_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/v2/modal_demo.py"
PAGE = Path(__file__).with_name("v2.html")


def parse_model_specs(items: list[str]) -> dict[str, str]:
    """NAME=PATH (local HF checkpoint) or NAME=http(s)://... (OpenAI-compatible endpoint)."""
    specs: dict[str, str] = {}
    for item in items:
        name, _, target = item.partition("=")
        if not name.strip() or not target.strip():
            raise ValueError(f"--model expects NAME=PATH_OR_URL, got {item!r}")
        specs[name.strip()] = target.strip()
    return specs


class ModelRegistry:
    """Named models; only one is resident at a time so MPS/RAM hold a single checkpoint."""

    def __init__(self, specs: dict[str, str], *, device: str = "auto", enable_thinking=False):
        self.specs, self.device, self.enable_thinking = specs, device, enable_thinking
        self._name, self._thinking, self._generator = None, None, None
        self._lock = threading.Lock()

    def kinds(self) -> list[dict]:
        return [{"name": name, "kind": "endpoint" if target.startswith(("http://", "https://"))
                 else "local", "modal": ".modal.run" in target}
                for name, target in self.specs.items()]

    def uses_modal(self) -> bool:
        return any(m["modal"] for m in self.kinds())

    def all_endpoints(self) -> bool:
        return all(m["kind"] == "endpoint" for m in self.kinds())

    def get(self, name: str, enable_thinking: bool | None = None):
        if name not in self.specs:
            raise ValueError("Unknown model")
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        with self._lock:
            if self._name != name or self._thinking != thinking:
                self._generator = None  # release the previous checkpoint before loading
                target = self.specs[name]
                if target.startswith(("http://", "https://")):
                    self._generator = OpenAIGenerator(target, name,
                                                      enable_thinking=thinking)
                else:
                    self._generator = HFGenerator(target, device=self.device,
                                                  enable_thinking=thinking)
                self._name, self._thinking = name, thinking
            return self._generator


def _endpoint_episode(cfg: EpisodeConfig, target: str, thinking: bool, out, stop,
                      trajectory_root: str, chromium_path: str | None):
    """One endpoint-model episode in its own process: BrowserGym keeps one global Playwright per
    process, so parallel browsers need separate processes. Events go back through ``out``."""
    def emit(kind: str, **data):
        out.put({"kind": kind, **data})

    try:
        run_free_url(cfg, OpenAIGenerator(target, cfg.model, enable_thinking=thinking), emit=emit,
                     stop=stop, trajectory_root=trajectory_root, chromium_path=chromium_path)
    except Exception as exc:
        emit("error", error=f"{type(exc).__name__}: {exc}")
        emit("outcome", outcome="error", steps=0)
    finally:
        out.put(None)


def modal_cli(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    modal = shutil.which("modal") or str(Path.home() / ".local/bin/modal")
    return subprocess.run([modal, *args], capture_output=True, text=True, timeout=timeout,
                          cwd=MODAL_SCRIPT.parents[2])


def modal_status() -> dict:
    """off: app not deployed · standby: deployed, no GPU running (free) · on: GPU container up."""
    try:
        done = modal_cli("app", "list", "--json", timeout=30)
        done.check_returncode()
        apps = [a for a in json.loads(done.stdout) if a.get("description") == MODAL_APP
                and a.get("state") in ("deployed", "ephemeral")]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"state": "unknown", "error": f"{type(exc).__name__}: {exc}"[:300]}
    if not apps:
        return {"state": "off", "containers": 0}
    containers = sum(int(a.get("tasks") or 0) for a in apps)
    return {"state": "on" if containers else "standby", "containers": containers,
            "gpu": os.environ.get("GPU", "T4")}  # what modal_demo.py was deployed with


NOISY_LOG = re.compile(r"Loading weights|is falling back to its reference|^\s*$")


def follow_modal_logs(lines: deque) -> None:
    """Keep the last lines of `modal app logs` for the page; restart when the stream ends
    (it does on every deploy or stop). Runs on a daemon thread for the server's lifetime."""
    while True:
        try:
            modal = shutil.which("modal") or str(Path.home() / ".local/bin/modal")
            with subprocess.Popen([modal, "app", "logs", MODAL_APP, "--timestamps"],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True) as proc:
                for line in proc.stdout:
                    line = line.replace("\r", "\n").rstrip().rsplit("\n", 1)[-1]
                    if not NOISY_LOG.search(line):
                        lines.append(line[:300])
        except OSError as exc:
            lines.append(f"(cannot read Modal logs: {exc})")
        time.sleep(5)


def event(data: dict) -> bytes:
    return ("data: " + json.dumps(data, ensure_ascii=True) + "\n\n").encode()


async def response(writer, code, body, content_type="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 409: "Conflict"}[code]
    writer.write((f"HTTP/1.1 {code} {reason}\r\nContent-Type: {content_type}\r\n"
                  f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data)
    await writer.drain()


def episode_config(params: dict[str, str], models: ModelRegistry) -> EpisodeConfig:
    model = params.get("model") or next(iter(models.specs))
    if model not in models.specs:
        raise ValueError("Unknown model")
    max_steps = int(params.get("max_steps") or 12)
    thinking = params.get("enable_thinking")
    if thinking is not None and thinking.lower() not in {"true", "false"}:
        raise ValueError("enable_thinking must be true or false")
    enable_thinking = (thinking.lower() == "true" if thinking is not None
                       else models.enable_thinking)
    max_new_tokens = int(params.get("max_new_tokens") or os.environ.get(
        "PILOT_MAX_NEW_TOKENS", "512" if enable_thinking else "128"))
    return EpisodeConfig(url=params.get("url", ""), goal=params.get("goal", "").strip(),
                         run_id=params.get("id", ""), model=model, max_steps=max_steps,
                         max_new_tokens=max_new_tokens, seed=int(params.get("seed") or 0),
                         enable_thinking=enable_thinking, stop_on_noop_repeat=True)


class V2Demo:
    def __init__(self, models: ModelRegistry, trajectory_dir: str, *,
                 chromium_path: str | None = None):
        self.models, self.trajectory_dir = models, trajectory_dir
        self.chromium_path = chromium_path
        self.active: dict[str, threading.Event] = {}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v2-demo")
        self.modal_logs: deque = deque(maxlen=200)
        if models.uses_modal():
            threading.Thread(target=follow_modal_logs, args=(self.modal_logs,), daemon=True,
                             name="modal-logs").start()
        # endpoint models run side by side, one process each; these threads only relay events
        self.relays = ThreadPoolExecutor(max_workers=max(1, len(models.specs)),
                                         thread_name_prefix="v2-relay")

    def _work(self, cfg: EpisodeConfig, q: queue.Queue, stop: threading.Event):
        def emit(kind: str, **data):
            q.put({"kind": kind, **data})

        try:
            emit("start", run_id=cfg.run_id, url=cfg.url, goal=cfg.goal, model=cfg.model,
                 max_steps=cfg.max_steps, trajectory_dir=str(Path(self.trajectory_dir,
                                                               cfg.run_id)))
            target = self.models.specs[cfg.model]
            if target.startswith(("http://", "https://")):
                self._relay(cfg, target, q, stop)
            else:
                generator = self.models.get(cfg.model, cfg.enable_thinking)
                run_free_url(cfg, generator, emit=emit, stop=stop,
                             trajectory_root=self.trajectory_dir,
                             chromium_path=self.chromium_path)
        except Exception as exc:  # reported to the page; the server keeps running
            emit("error", error=f"{type(exc).__name__}: {exc}")
            emit("outcome", outcome="error", steps=0)
        finally:
            self.active.pop(cfg.run_id, None)
            q.put({"kind": "complete"})

    def _relay(self, cfg: EpisodeConfig, target: str, q: queue.Queue, stop: threading.Event):
        ctx = multiprocessing.get_context("spawn")
        out, child_stop = ctx.Queue(), ctx.Event()
        proc = ctx.Process(target=_endpoint_episode, daemon=True,
                           args=(cfg, target, cfg.enable_thinking, out, child_stop, self.trajectory_dir,
                                 self.chromium_path))
        proc.start()
        try:
            while True:
                try:
                    item = out.get(timeout=1)
                except queue.Empty:
                    if stop.is_set():
                        child_stop.set()
                    if not proc.is_alive():
                        raise RuntimeError(f"episode process exited ({proc.exitcode})")
                    continue
                if item is None:
                    break
                q.put(item)
        finally:
            proc.join(5)

    async def stream(self, writer, cfg: EpisodeConfig):
        q, stop = queue.Queue(), threading.Event()
        self.active[cfg.run_id] = stop
        endpoint = self.models.specs[cfg.model].startswith(("http://", "https://"))
        (self.relays if endpoint else self.worker).submit(self._work, cfg, q, stop)
        try:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n")
            await writer.drain()
            while True:
                try:
                    data = await asyncio.to_thread(q.get, True, 10)
                except queue.Empty:
                    writer.write(b": heartbeat\n\n")
                    await writer.drain()
                    continue
                writer.write(event(data))
                await writer.drain()
                if data["kind"] == "complete":
                    break
        finally:
            stop.set()  # a disconnected viewer stops the episode before its next action

    async def handle(self, reader, writer):
        try:
            line = await asyncio.wait_for(reader.readline(), 10)
            method, target, _ = line.decode().split(" ", 2)
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                pass
            path = urlsplit(target)
            params = {k: v[0] for k, v in parse_qs(path.query).items()}
            if method == "GET" and path.path == "/api/run":
                # local checkpoints run one at a time; endpoint models may run side by side
                if self.active and (not self.models.all_endpoints()
                                    or len(self.active) >= len(self.models.specs)):
                    await response(writer, 409, {"error": "A run is active; wait or stop it"})
                    return
                if not re.fullmatch(r"[a-zA-Z0-9-]{1,80}", params.get("id", "")):
                    raise ValueError("A run id is required")
                if (self.trajectory_dir and
                        (Path(self.trajectory_dir) / params["id"]).exists()):
                    raise ValueError("Run id already used; choose a new id")
                await self.stream(writer, episode_config(params, self.models))
            elif method == "POST" and path.path == "/api/stop":
                stop = self.active.get(params.get("id", ""))
                if stop:
                    stop.set()
                await response(writer, 200, {"stopping": bool(stop)})
            elif method == "POST" and path.path in ("/api/modal-stop", "/api/modal-start"):
                if not self.models.uses_modal():
                    raise ValueError("No Modal models in this demo")
                # stop: the GPU containers end now. start: redeploy (same URLs); the GPU itself
                # only starts on the next model call.
                args = (["app", "stop", "-y", MODAL_APP] if path.path.endswith("stop")
                        else ["deploy", str(MODAL_SCRIPT)])
                try:
                    done = await asyncio.to_thread(modal_cli, *args, timeout=300)
                    ok, output = done.returncode == 0, (done.stdout + done.stderr).strip()
                except (OSError, subprocess.TimeoutExpired) as exc:
                    ok, output = False, f"{type(exc).__name__}: {exc}"
                await response(writer, 200 if ok else 502, {"ok": ok, "output": output[-500:]})
            elif method == "GET" and path.path == "/api/modal-logs":
                await response(writer, 200, {"lines": list(self.modal_logs)})
            elif method == "GET" and path.path == "/api/modal-status":
                await response(writer, 200, await asyncio.to_thread(modal_status))
            elif method == "GET" and path.path == "/api/models":
                await response(writer, 200, self.models.kinds())
            elif method == "GET" and path.path == "/api/status":
                await response(writer, 200, {"active": list(self.active)})
            elif method == "GET" and path.path == "/":
                await response(writer, 200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                await response(writer, 404, {"error": "Not found"})
        except (ValueError, UnicodeError) as exc:
            await response(writer, 400, {"error": str(exc)})
        except (ConnectionError, asyncio.IncompleteReadError, TimeoutError):
            pass
        finally:
            writer.close()


async def serve(host: str, port: int, demo: V2Demo):
    server = await asyncio.start_server(demo.handle, host, port)
    print(f"v2 demo listening on http://{host}:{port}", flush=True)
    async with server:
        await server.serve_forever()


def main(argv: list[str] | None = None):
    from tiny_eyes.v2_demo.browser import find_chromium

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--model", action="append", default=None,
                        help="NAME=PATH or NAME=http://host:port/v1 (repeatable)")
    parser.add_argument("--device", default="auto", help="auto | mps | cpu (local HF only)")
    parser.add_argument("--enable-thinking", action="store_true",
                        default=os.environ.get("PILOT_ENABLE_THINKING", "false").lower()
                        in {"1", "true", "yes"},
                        help="default the per-run control to thinking on")
    parser.add_argument("--trajectory-dir", default=DEFAULT_TRAJECTORY_DIR)
    parser.add_argument("--chromium-path", default=None)
    args = parser.parse_args(argv)
    specs = parse_model_specs(args.model or [DEFAULT_MODEL])
    models = ModelRegistry(specs, device=args.device, enable_thinking=args.enable_thinking)
    demo = V2Demo(models, args.trajectory_dir,
                  chromium_path=args.chromium_path or find_chromium())
    asyncio.run(serve(args.host, args.port, demo))


if __name__ == "__main__":
    main()
