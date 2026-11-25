"""v2 viewer: stdlib HTTP + SSE, free URL + goal, BrowserGym observation, one run at a time.

Run locally on the M5:
    python -m tiny_eyes.v2_demo --port 8093 --model qwen3.5-0.8b=runs/v2-smoke/hf

The v1 Mirage demo (tiny_eyes.demo.server, port 8090) is separate and unchanged.
Each episode runs in its own worker thread (Playwright's sync API must stay on one thread);
the HTTP handler only streams events. Stop takes effect before the next action or model call.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import re
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from tiny_eyes.v2_demo.episode import EpisodeConfig, run_free_url
from tiny_eyes.v2_demo.compare import comparison_path, export_html
from tiny_eyes.v2_demo.generate import HFGenerator, OpenAIGenerator

DEFAULT_MODEL = "qwen3.5-0.8b=runs/v2-smoke/hf"
DEFAULT_TRAJECTORY_DIR = "runs/v2-demo/trajectories"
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
        self._name, self._generator = None, None
        self._lock = threading.Lock()

    def kinds(self) -> list[dict[str, str]]:
        return [{"name": name, "kind": "endpoint" if target.startswith(("http://", "https://"))
                 else "local"} for name, target in self.specs.items()]

    def get(self, name: str):
        if name not in self.specs:
            raise ValueError("Unknown model")
        with self._lock:
            if self._name != name:
                self._release_locked()
                target = self.specs[name]
                if target.startswith(("http://", "https://")):
                    self._generator = OpenAIGenerator(
                        target, name, enable_thinking=self.enable_thinking,
                        api_key=os.environ.get("TINY_EYES_MODEL_TOKEN") or None)
                else:
                    self._generator = HFGenerator(target, device=self.device,
                                                  enable_thinking=self.enable_thinking)
                self._name = name
            return self._generator

    def _release_locked(self):
        self._generator, self._name = None, None
        import gc
        gc.collect()
        try:
            import torch
            if torch.backends.mps.is_available(): torch.mps.empty_cache()
        except (ImportError, AttributeError):
            pass

    def release(self):
        with self._lock:
            self._release_locked()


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
    return EpisodeConfig(url=params.get("url", "https://example.com"), goal=params.get("goal", "").strip(),
                         run_id=params.get("id", ""), model=model, max_steps=max_steps,
                         seed=int(params.get("seed") or 0), task=params.get("task", ""))


def comparison_configs(params: dict[str, str], models: ModelRegistry) -> list[EpisodeConfig]:
    names = [params.get("original") or next(iter(models.specs)),
             params.get("trained") or list(models.specs)[min(1, len(models.specs)-1)]]
    if len(models.specs) < 2 or any(name not in models.specs for name in names):
        raise ValueError("Both mode requires two configured models")
    common = dict(url=params.get("url", "https://example.com"),
                  goal=params.get("goal", "").strip(), max_steps=int(params.get("max_steps") or 12),
                  seed=int(params.get("seed") or 0), task=params.get("task", ""))
    return [EpisodeConfig(**common, run_id=f"{params['id']}-{i}", model=name)
            for i, name in enumerate(names)]


class V2Demo:
    def __init__(self, models: ModelRegistry, trajectory_dir: str, *,
                 chromium_path: str | None = None):
        self.models, self.trajectory_dir = models, trajectory_dir
        self.chromium_path = chromium_path
        self.active: dict[str, threading.Event] = {}

    def _work(self, cfg: EpisodeConfig, q: queue.Queue, stop: threading.Event):
        def emit(kind: str, **data):
            q.put({"kind": kind, **data})

        try:
            emit("start", run_id=cfg.run_id, url=cfg.url, goal=cfg.goal, model=cfg.model,
                 task=cfg.task, seed=cfg.seed, max_steps=cfg.max_steps, trajectory_dir=str(Path(self.trajectory_dir,
                                                               cfg.run_id)))
            generator = self.models.get(cfg.model)
            generator.greedy = False
            run_free_url(cfg, generator, emit=emit, stop=stop,
                         trajectory_root=self.trajectory_dir, chromium_path=self.chromium_path)
        except Exception as exc:  # reported to the page; the server keeps running
            emit("error", error=f"{type(exc).__name__}: {exc}")
            emit("outcome", outcome="error", steps=0)
        finally:
            self.active.pop(cfg.run_id, None)
            q.put({"kind": "complete"})

    async def stream(self, writer, cfg: EpisodeConfig):
        q, stop = queue.Queue(), threading.Event()
        self.active[cfg.run_id] = stop
        worker = threading.Thread(target=self._work, args=(cfg, q, stop), daemon=True,
                                  name=f"v2-{cfg.run_id}")
        worker.start()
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

    async def stream_compare(self, writer, params: dict[str, str]):
        run_id = params["id"]
        cfgs = comparison_configs(params, self.models)
        q, stop = queue.Queue(), threading.Event()
        self.active[run_id] = stop

        def work():
            try:
                for label, cfg in zip(("Original", "RL-trained"), cfgs):
                    if stop.is_set(): break
                    if "generator" in locals():
                        generator = None
                    self.models.release()
                    q.put({"kind": "agent_start", "agent": label, "model": cfg.model,
                           "run_id": cfg.run_id})
                    generator = self.models.get(cfg.model)
                    generator.greedy = True
                    run_free_url(cfg, generator,
                        emit=lambda kind, **data: q.put({"kind": kind, "agent": label, **data}),
                        stop=stop, trajectory_root=self.trajectory_dir,
                        chromium_path=self.chromium_path)
                q.put({"kind": "compare_complete"})
            except Exception as exc:
                q.put({"kind": "error", "error": f"{type(exc).__name__}: {exc}"})
                q.put({"kind": "compare_complete"})
            finally:
                self.active.pop(run_id, None)

        threading.Thread(target=work, daemon=True, name=f"v2-compare-{run_id}").start()
        try:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")
            await writer.drain()
            while True:
                try: data = await asyncio.to_thread(q.get, True, 10)
                except queue.Empty:
                    writer.write(b": heartbeat\n\n"); await writer.drain(); continue
                writer.write(event(data)); await writer.drain()
                if data["kind"] == "compare_complete": break
        finally:
            stop.set()

    async def handle(self, reader, writer):
        try:
            content_length = 0
            line = await asyncio.wait_for(reader.readline(), 10)
            method, target, _ = line.decode().split(" ", 2)
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                if line.lower().startswith(b"content-length:"):
                    content_length = int(line.split(b":", 1)[1].strip())
            path = urlsplit(target)
            params = {k: v[0] for k, v in parse_qs(path.query).items()}
            if method == "GET" and path.path == "/api/run":
                if self.active:
                    await response(writer, 409, {"error": "A run is active; wait or stop it"})
                    return
                if not re.fullmatch(r"[a-zA-Z0-9-]{1,80}", params.get("id", "")):
                    raise ValueError("A run id is required")
                if (self.trajectory_dir and
                        (Path(self.trajectory_dir) / params["id"]).exists()):
                    raise ValueError("Run id already used; choose a new id")
                await self.stream(writer, episode_config(params, self.models))
            elif method == "GET" and path.path == "/api/compare":
                if self.active:
                    await response(writer, 409, {"error": "A run is active; wait or stop it"})
                    return
                if not re.fullmatch(r"[a-zA-Z0-9-]{1,80}", params.get("id", "")):
                    raise ValueError("A run id is required")
                await self.stream_compare(writer, params)
            elif method == "POST" and path.path == "/api/export":
                body = await reader.readexactly(content_length)
                payload = json.loads(body)
                output = comparison_path(payload.get("title", "comparison"))
                export_html(payload.get("comparisons", []), output, payload.get("title", "Tiny Eyes v2 comparison"))
                await response(writer, 200, {"path": str(output)})
            elif method == "POST" and path.path == "/api/stop":
                stop = self.active.get(params.get("id", ""))
                if stop:
                    stop.set()
                await response(writer, 200, {"stopping": bool(stop)})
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
                        help="ask the chat template for thinking (training used it off)")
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
