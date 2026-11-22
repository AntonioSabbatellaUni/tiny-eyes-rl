"""Lease env workers to concurrent rollouts (one episode per worker at a time).

    python -m tiny_eyes.pool --port 8900 --workers http://127.0.0.1:9000,http://127.0.0.1:9001
    GET  /lease    -> {"url": ...}  (blocks up to 600 s until a worker is free)
    POST /release {"url": ...}

verl runs agent loops as coroutines in several processes, so the pool must be a service.
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_free: list[str] = []
_cond = threading.Condition()


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/lease":
            return self._reply(404, {})
        with _cond:
            if not _cond.wait_for(lambda: _free, timeout=600):
                return self._reply(503, {"error": "no free env worker"})
            self._reply(200, {"url": _free.pop()})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with _cond:
            if req["url"] not in _free:
                _free.append(req["url"])
            _cond.notify()
        self._reply(200, {"ok": True})

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8900)
    ap.add_argument("--workers", required=True)
    a = ap.parse_args()
    _free.extend(a.workers.split(","))
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
