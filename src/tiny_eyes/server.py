"""HTTP wrapper around one TinyEyesEnv (one browser per process, one port per worker).

    POST /reset {"task": "miniwob.click-link", "seed": 3}  -> {"goal", "obs"}
    POST /step  {"action": 'click(2)'}                     -> {"obs", "reward", "done", "error"}
    GET  /health                                           -> {"ok": true}

Start N workers: python -m tiny_eyes.server --port 9000 (and 9001, ...). The trainer's agent
loop keeps a pool of worker URLs. Stdlib only, so it adds no dependencies to either venv.
"""
import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

_current = None  # ONE browser per worker: the container has a hard process/thread cap


def _env_for(task: str):
    """Reuse the open browser for the same task; close it before switching task."""
    global _current
    from tiny_eyes.env import TinyEyesEnv

    if _current is not None and _current.task != task:
        _current.close()
        _current = None
    if _current is None:
        _current = TinyEyesEnv(task, max_steps=10_000)  # step limit is the trainer's job
    return _current


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._reply(200 if self.path == "/health" else 404, {"ok": self.path == "/health"})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/reset":
                env = _env_for(req["task"])
                obs = env.reset(int(req["seed"]))
                return self._reply(200, {"goal": obs.goal, "obs": obs.text})
            if self.path == "/step":
                if _current is None:
                    return self._reply(400, {"error": "call /reset first"})
                r = _current.step(req["action"])
                return self._reply(200, {"obs": r.obs.text, "reward": r.reward, "done": r.done,
                                         "error": r.error})
            self._reply(404, {"error": "unknown path"})
        except Exception as e:  # never kill the worker on a bad request
            traceback.print_exc(file=sys.stderr)
            self._reply(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *args):  # quiet
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    HTTPServer((a.host, a.port), Handler).serve_forever()  # single-threaded on purpose


if __name__ == "__main__":
    main()
