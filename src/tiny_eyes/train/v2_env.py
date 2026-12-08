"""Environment transports for the v2 agent loop. No verl imports, so it is unit-testable.

Two transports return the same message shapes to the loop (the BrowserGym worker protocol):

* local  (default): one BrowserGym worker process per trajectory, from `TINY_EYES_V2_ENV_PYTHON`
  (e.g. /venv/env/bin/python on the GPU box) or a Docker image (`TINY_EYES_V2_DOCKER_IMAGE`,
  `--network none`). Concurrency is bounded by `TINY_EYES_V2_MAX_LOCAL_ENVS`.
* remote (flag): `TINY_EYES_V2_ENV_URL` points at the env pool (`tiny_eyes.v2_env_server`, run on
  the 2019 Mac and reached through a tunnel). `TINY_EYES_V2_ENV_TOKEN` is its bearer token
  (the server's TINY_EYES_POOL_TOKEN). The token is never logged.

Loop messages (what `reset`, `request` return; the last one is always an observation or a result):

  observation  {"type", "goal", "tree", "url", "step", "terminal"}
  action_error {"type", "error"}                       policy's action rejected, episode continues
  screenshot   {"type", "png" (base64), "width", "height"}   only after get_screenshot()
  result       {"type", "reward", "terminated", "truncated", "error"?}   episode over
  tool_result  {"type", "tool", "text"}   read_element / find_text answer; the page is unchanged

Remote calls use the env pool's lease protocol (see tiny_eyes/v2_env_server.py):
  POST /leases                   -> lease
  POST /leases/<id>/reset        -> observation
  POST /leases/<id>/step         -> observation | action_error | result (reward, terminated, truncated)
  POST /leases/<id>/screenshot   -> image/png bytes (X-Obs-Version)
  POST /leases/<id>/release      -> released. The final reward is kept client-side; release returns none.

The client waits for a slot when lease acquisition explicitly returns pool_exhausted.
Transport failures (timeout, reset) are resent with the SAME body and request_id: the pool serializes
calls per lease and replays the first outcome, so an action never runs twice. HTTP 503 infra_error
(browser lost) raises EnvInfraError; the agent loop then restarts the whole episode on a new lease.
Release is idempotent: 404 lease_not_found on release counts as released. Other errors fail the
trajectory.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import struct
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from tiny_eyes.train.episode import EnvError

REPO = Path(__file__).resolve().parents[3]
SCREEN = REPO / "scripts/v2/miniwob_screen.py"
MANIFEST = REPO / "manifests/v2_miniwob_tasks.json"
WEBSHOP_MANIFEST = REPO / "manifests/v2_webshop_tasks.json"
TERMINAL_TYPES = ("observation", "result", "tool_result")
READ_TIMEOUT_S = float(os.environ.get("TINY_EYES_V2_ENV_TIMEOUT_S", "180"))
LEASE_RETRIES = 60

_local_sem: asyncio.Semaphore | None = None


class EnvInfraError(EnvError):
    """The pool lost this lease's browser (HTTP 503 infra_error): the episode cannot continue."""


class _TransportError(EnvError):
    """No HTTP answer (timeout, reset): safe to resend the same request_id, the pool replays it."""


TRANSPORT_RETRIES = int(os.environ.get("TINY_EYES_V2_ENV_TRANSPORT_RETRIES", "3"))


class _PoolBusy(EnvError):
    """Lease acquisition was rejected before a slot was allocated."""


DEV_SEED0 = 300_000  # validation-only dev seeds of the test families (scripts/v2/make_dataset.py)


def guard_task(task: str, split: str = "train", seed: int | None = None) -> None:
    """Reserved test-split tasks are refused by the trainer, whatever the dataset says.

    Exception: validation (never trained on) may score a MiniWoB test family on a dev seed
    (>= DEV_SEED0); the frozen eval keeps its 200000+ seeds."""
    if task.startswith("webshop/"):
        if split not in {"train", "validation"}:
            raise EnvError(f"refusing WebShop {split}-split task {task}")
        if not WEBSHOP_MANIFEST.exists():
            raise EnvError("WebShop task manifest is missing")
        try:
            idx = int(task.split("/", 1)[1].removeprefix("goal"))
        except (IndexError, ValueError):
            raise EnvError(f"invalid WebShop goal task {task!r}") from None
        allowed = {int(item["task_id"]) for item in
                   json.loads(WEBSHOP_MANIFEST.read_text()).get(split, [])}
        if idx not in allowed:
            raise EnvError(f"refusing WebShop goal {idx} outside the {split} split")
        return
    if not MANIFEST.exists():
        return
    # Frozen evaluation (miniwob_screen.py --purpose eval) may run the test split; training never sets it.
    if os.environ.get("TINY_EYES_V2_EVAL_ONLY") == "1":
        return
    test_tasks = {item["task_id"] for item in json.loads(MANIFEST.read_text()).get("test", [])}
    if task in test_tasks and not (split == "validation" and seed is not None and int(seed) >= DEV_SEED0):
        raise EnvError(f"refusing to train on reserved test-split task {task}")


def worker_command() -> list[str]:
    """Local worker command. Never falls back silently to the trainer's own Python."""
    custom = os.environ.get("TINY_EYES_V2_WORKER_CMD")
    if custom:
        return shlex.split(custom)
    py = os.environ.get("TINY_EYES_V2_ENV_PYTHON")
    if py:
        return [py, str(SCREEN), "--browser-worker"]
    image = os.environ.get("TINY_EYES_V2_DOCKER_IMAGE", "tiny-eyes-env")
    return ["docker", "run", "--rm", "-i", "--network", "none",
            "-e", "PYTHONPATH=/repo/src", "-v", f"{REPO}:/repo:ro", "-w", "/repo", image,
            "python", "scripts/v2/miniwob_screen.py", "--browser-worker"]


def env_url() -> str | None:
    return os.environ.get("TINY_EYES_V2_ENV_URL") or None


def _local_semaphore() -> asyncio.Semaphore:
    global _local_sem
    if _local_sem is None:
        _local_sem = asyncio.Semaphore(int(os.environ.get("TINY_EYES_V2_MAX_LOCAL_ENVS", "4")))
    return _local_sem


def _observation_message(obs: dict, step: int, terminal: bool) -> dict:
    return {"type": "observation", "goal": obs.get("goal", ""), "tree": obs.get("axtree", obs.get("tree", "")),
            "url": obs.get("url", ""), "step": step, "terminal": terminal}


class LocalWorkerEnv:
    """One BrowserGym worker subprocess per trajectory (JSON lines over stdin/stdout)."""

    transport = "local"

    def __init__(self, command: list[str], on_close=None):
        self.command = command
        self.process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task | None = None
        self._on_close = on_close
        self.stderr_tail = ""

    async def open(self) -> None:
        self.process = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=16 * 1024 * 1024,
        )
        assert self.process.stderr is not None
        self._stderr_task = asyncio.create_task(self.process.stderr.read(64 * 1024))

    async def request(self, payload: dict) -> list[dict]:
        assert self.process and self.process.stdin and self.process.stdout
        self.process.stdin.write((json.dumps(payload) + "\n").encode())
        await self.process.stdin.drain()
        messages: list[dict] = []
        while True:
            line = await asyncio.wait_for(self.process.stdout.readline(), timeout=READ_TIMEOUT_S)
            if not line:
                raise EnvError("BrowserGym worker exited without a response")
            message = json.loads(line)
            messages.append(message)
            if message.get("type") in TERMINAL_TYPES:
                return messages

    async def reset(self, task: str, seed: int, split: str = "train") -> list[dict]:
        guard_task(task, split, seed)
        if task.startswith("webshop/"):
            raise EnvError("WebShop requires the remote lease environment")
        return await self.request({"task": task, "seed": int(seed)})

    async def close(self) -> None:
        """Idempotent. Worker errors travel in its result message, so close never raises for them."""
        process, self.process = self.process, None
        try:
            if process is not None:
                try:
                    if process.stdin and not process.stdin.is_closing():
                        process.stdin.close()
                    await asyncio.wait_for(process.wait(), timeout=10)
                except (asyncio.TimeoutError, BrokenPipeError, ConnectionResetError):
                    process.kill()
                    await process.wait()
                if self._stderr_task is not None:
                    self.stderr_tail = (await self._stderr_task).decode(errors="replace")[-2000:]
                    self._stderr_task = None
        finally:
            if self._on_close is not None:
                on_close, self._on_close = self._on_close, None
                on_close()


class RemoteEnv:
    """Client for the env pool's lease protocol. One lease per trajectory."""

    transport = "remote"

    def __init__(self, base_url: str, token: str | None = None, timeout: float = READ_TIMEOUT_S):
        self.base = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.rollout_id = uuid.uuid4().hex
        self.lease_id: str | None = None
        self.obs: dict = {}
        self.obs_version: int | None = None
        self.steps = 0
        self.reward = 0.0
        self.terminated = False
        self.over = False
        self.released = False

    # --- HTTP -------------------------------------------------------------------------
    def _call(self, method: str, path: str, body: dict | None = None,
              raw: bool = False) -> tuple[object, dict]:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json", "Accept": "application/json, image/png"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = response.read()
                meta = {k.lower(): v for k, v in response.headers.items()}
        except urllib.error.HTTPError as err:
            try:
                detail = json.loads(err.read()).get("error", {})
            except (ValueError, AttributeError):
                detail = {}
            cls = detail.get("class", "http_error") if isinstance(detail, dict) else "http_error"
            message = f"env pool {method} {path} -> HTTP {err.code} {cls}"
            if method == "POST" and path == "/leases" and err.code == 503 and cls == "pool_exhausted":
                raise _PoolBusy(message) from err
            if err.code == 503 and cls == "infra_error":
                raise EnvInfraError(message) from err
            if err.code == 404 and cls == "lease_not_found" and path.endswith("/release"):
                return {"released": True, "already": True}, {}  # a resent release after a lost reply
            raise EnvError(message) from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            raise _TransportError(f"env pool {method} {path} failed: {type(err).__name__}") from err
        if raw:
            return payload, meta
        return (json.loads(payload) if payload else {}), meta

    async def _acall(self, method: str, path: str, body: dict | None = None,
                     raw: bool = False) -> tuple[object, dict]:
        for attempt in range(TRANSPORT_RETRIES + 1):
            try:  # same body and request_id: the pool serializes per lease and replays outcomes
                return await asyncio.to_thread(self._call, method, path, body, raw)
            except _TransportError:
                if attempt == TRANSPORT_RETRIES:
                    raise
                await asyncio.sleep(2 ** attempt)

    def _lease_path(self, op: str) -> str:
        if self.lease_id is None:
            raise EnvError("remote lease not acquired")
        return f"/leases/{self.lease_id}/{op}"

    # --- episode ----------------------------------------------------------------------
    async def open(self) -> None:
        body = {"rollout_id": self.rollout_id, "request_id": uuid.uuid4().hex}
        for attempt in range(LEASE_RETRIES + 1):
            try:
                out, _ = await self._acall("POST", "/leases", body)
                self.lease_id = str(out["lease_id"])
                return
            except _PoolBusy:
                if attempt == LEASE_RETRIES:
                    raise
                await asyncio.sleep(1)

    async def reset(self, task: str, seed: int, split: str = "train") -> list[dict]:
        guard_task(task, split, seed)
        if self.lease_id is None:
            await self.open()
        out, _ = await self._acall("POST", self._lease_path("reset"), {
            "request_id": uuid.uuid4().hex, "task_id": task, "seed": int(seed), "split": split})
        self._take(out)
        self.steps = 0
        self.reward, self.terminated, self.over = 0.0, False, False
        return [_observation_message(self.obs, 0, False)]

    def _take(self, out: dict) -> None:
        self.obs = out["obs"]
        self.obs_version = int(out["obs_version"])

    async def request(self, payload: dict) -> list[dict]:
        if payload.get("kind") == "screenshot":
            return await self._screenshot()
        if payload.get("kind") == "stop" or payload.get("action") == "done()":
            await self._release()
            return [{"type": "result", "reward": self.reward, "terminated": self.terminated,
                     "truncated": not self.terminated}]
        if payload.get("kind") != "action":
            raise EnvError(f"unsupported payload kind: {payload.get('kind')!r}")
        if self.obs_version is None:
            raise EnvError("remote episode not reset")
        out, _ = await self._acall("POST", self._lease_path("step"), {
            "request_id": uuid.uuid4().hex, "obs_version": self.obs_version,
            "action": payload["action"]})
        if "tool_result" in out:  # observation-only tool: the page, obs_version and step count stay
            return [{"type": "tool_result", "tool": out.get("tool", ""), "text": out["tool_result"]}]
        self._take(out)
        self.steps += 1
        self.reward = float(out.get("reward", 0.0))
        self.terminated = bool(out.get("terminated"))
        truncated = bool(out.get("truncated"))
        self.over = self.terminated or truncated
        messages: list[dict] = []
        if out.get("error"):
            cls = (out["error"] or {}).get("class", "action_error") if isinstance(out["error"], dict) else "action_error"
            messages.append({"type": "action_error", "error": str(cls)})
        if self.over:  # the step budget can end the episode on the same call as an error
            messages.append({"type": "result", "reward": self.reward, "terminated": self.terminated,
                             "truncated": truncated})
        else:
            messages.append(_observation_message(self.obs, self.steps, False))
        return messages

    async def _screenshot(self) -> list[dict]:
        raw, meta = await self._acall("POST", self._lease_path("screenshot"), {
            "request_id": uuid.uuid4().hex, "obs_version": self.obs_version}, raw=True)
        if not isinstance(raw, (bytes, bytearray)) or raw[:8] != b"\x89PNG\r\n\x1a\n":
            raise EnvError("env pool screenshot did not return a PNG")
        width, height = struct.unpack(">II", raw[16:24]) if len(raw) >= 24 else (0, 0)
        return [{"type": "screenshot", "png": base64.b64encode(raw).decode(),
                 "width": width, "height": height},
                _observation_message(self.obs, self.steps, self.over)]

    async def _release(self) -> None:
        if self.lease_id is None or self.released:
            return
        self.released = True
        await self._acall("POST", self._lease_path("release"), {})

    async def close(self) -> None:
        """Idempotent; the server also expires leases on its own TTL, so failures are tolerated."""
        try:
            await self._release()
        except EnvError:
            pass


async def open_env(*, token: str | None = None):
    """Return a started env for one trajectory: remote when TINY_EYES_V2_ENV_URL is set."""
    url = env_url()
    if url:
        env = RemoteEnv(url, token=token or os.environ.get("TINY_EYES_V2_ENV_TOKEN") or None)
        await env.open()
        return env
    sem = _local_semaphore()
    await sem.acquire()  # bounds concurrent Chromium processes on the box (pids and RAM)
    env = LocalWorkerEnv(worker_command(), on_close=sem.release)
    try:
        await env.open()
    except BaseException:
        sem.release()
        raise
    return env
