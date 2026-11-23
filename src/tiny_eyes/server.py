"""HTTP env worker: one Chromium + one Mirage per process, K isolated slots (browser contexts).

    POST /s/<k>/reset {"task": "miniwob.click-link", "seed": 3}  -> {"goal", "obs"}
    POST /s/<k>/step  {"action": 'click(2)', "same_reply": false} -> {"obs", "reward", "done", "error"}
    GET  /health                                                 -> {"ok": true, "slots": K}

Each slot is one env (any task; a task switch is just a page load). The pool leases slot URLs
(http://host:port/s/<k>), so one episode owns a slot at a time while the K slots of a process
run concurrently: browser waits overlap, Mirage calls are serialized per process.

    python -m tiny_eyes.server --port 9000 --slots 3

Stdlib asyncio HTTP, so it adds no dependencies. Run it in the env container / env venv.
"""
import argparse
import asyncio
import json
import re
import sys
import traceback

_ROUTE = re.compile(r"^/s/(\d+)/(reset|step)$")


class Worker:
    def __init__(self, slots: int, dsf: float, settle_ms: int):
        self.n, self.dsf, self.settle_ms = slots, dsf, settle_ms

    async def start(self):
        from tiny_eyes.fastenv import Browser

        self.browser = await Browser(self.dsf, self.settle_ms).start()
        self.slots = [await self.browser.slot() for _ in range(self.n)]
        self.locks = [asyncio.Lock() for _ in range(self.n)]
        return self

    async def handle(self, k: int, op: str, req: dict) -> dict:
        async with self.locks[k]:
            slot = self.slots[k]
            if op == "reset":
                try:
                    obs = await slot.reset(req["task"], int(req["seed"]))
                except Exception:  # broken context (crashed tab, stuck page): replace it once
                    traceback.print_exc(file=sys.stderr)
                    await _quiet(slot.close())
                    slot = self.slots[k] = await self.browser.slot()
                    obs = await slot.reset(req["task"], int(req["seed"]))
                return {"goal": obs.goal, "obs": obs.text}
            if slot.task is None:
                raise LookupError("call reset first")
            r = await slot.step(req["action"], bool(req.get("same_reply")))
            return {"obs": r.obs.text, "reward": r.reward, "done": r.done, "error": r.error}


async def _quiet(coro):
    try:
        await coro
    except Exception:
        pass


def _response(code: int, body: dict) -> bytes:
    data = json.dumps(body).encode()
    reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error"}[code]
    return (f"HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data


def serve(worker: Worker):
    async def on_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            method, path, _ = (await reader.readline()).decode().split(" ", 2)
            length = 0
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                name, _, value = line.decode().partition(":")
                if name.strip().lower() == "content-length":
                    length = int(value)
            body = await reader.readexactly(length) if length else b""
            if method == "GET" and path == "/health":
                p = worker.browser.perception
                out = _response(200, {"ok": True, "slots": worker.n, "mirage_calls": p.calls,
                                      "cache_hits": p.hits})
            elif method == "POST" and (m := _ROUTE.match(path)) and int(m[1]) < worker.n:
                try:
                    out = _response(200, await worker.handle(int(m[1]), m[2], json.loads(body)))
                except LookupError as e:
                    out = _response(400, {"error": str(e)})
                except Exception as e:  # never kill the worker on a bad request
                    traceback.print_exc(file=sys.stderr)
                    out = _response(500, {"error": f"{type(e).__name__}: {e}"})
            else:
                out = _response(404, {"error": "unknown path"})
            writer.write(out)
            await writer.drain()
        except Exception:
            traceback.print_exc(file=sys.stderr)
        finally:
            writer.close()
    return on_conn


async def amain(a):
    worker = await Worker(a.slots, a.dsf, a.settle_ms).start()
    server = await asyncio.start_server(serve(worker), a.host, a.port)
    print(f"env worker on {a.host}:{a.port} with {a.slots} slots", flush=True)
    async with server:
        await server.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--slots", type=int, default=2, help="isolated browser contexts (parallel envs)")
    ap.add_argument("--dsf", type=float, default=4.5, help="device pixels per CSS px for Mirage")
    ap.add_argument("--settle-ms", type=int, default=100, help="wait after an action before observing")
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
