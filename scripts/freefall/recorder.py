"""Records every model call and forwards it to OpenRouter, or to our own vLLM server when UPSTREAM is set (modal_serve.py). Listens on a unix socket shared with the offline Freefall container.
URL: /<episode>/v1/chat/completions. The key stays here (file), is never logged. Stops at BUDGET dollars."""

import http.client
import json
import os
import socketserver
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler

KEY = open(os.environ["KEY_FILE"]).read().strip()
SOCK, OUT = "/shared/model.sock", "/shared/calls"
BUDGET = float(os.environ.get("BUDGET", "0.9"))
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash-1214")
RESERVE = 0.005  # dollars, more than any call so far
EFFORT = os.environ.get("EFFORT", "low")
UPSTREAM = os.environ.get("UPSTREAM", "")  # host name of an OpenAI-compatible vLLM server
HOST, PATH = (UPSTREAM, "/v1") if UPSTREAM else ("openrouter.ai", "/api/v1")
os.makedirs(OUT, exist_ok=True)
lock = threading.Lock()
spent = [
    sum(json.loads(line).get("cost") or 0 for f in os.listdir(OUT) for line in open(f"{OUT}/{f}"))
]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def address_string(self):
        return "unix"

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.reply(
            200, {"object": "list", "data": [{"id": MODEL, "object": "model"}], "spent": spent[0]}
        )

    def do_POST(self):
        ep = self.path.strip("/").split("/")[0]
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not ep.replace("-", "").replace("_", "").isalnum():
            return self.reply(400, {"error": {"message": "bad episode"}})
        with lock:  # parallel calls must not all pass the check: each one holds RESERVE until its real cost is known
            over = spent[0] + RESERVE > BUDGET
            spent[0] += 0 if over else RESERVE
        if over:
            with lock, open(f"{OUT}/{ep}.jsonl", "a") as f:
                f.write(
                    json.dumps(
                        dict(
                            episode=ep,
                            t=time.time(),
                            status=402,
                            error="budget reached",
                            text="",
                            cost=0,
                        )
                    )
                    + "\n"
                )
            return self.reply(402, {"error": {"message": f"budget {BUDGET} reached"}})
        up = {**req, "model": MODEL, "stream": True}
        for k in ("max_completion_tokens", "reasoning_effort", "stream_options"):
            up.pop(k, None)
        if UPSTREAM:  # thinking on, as in sft_train.py; the limit covers reasoning and commands
            up |= {
                "max_tokens": 1600,
                "chat_template_kwargs": {"enable_thinking": True},
                "stream_options": {"include_usage": True},
            }
        else:
            up |= {
                "reasoning": {"effort": EFFORT},
                "max_tokens": (req.get("max_tokens") or 800) + 3000,
                "usage": {"include": True},
                "provider": {"quantizations": ["fp8"], "sort": "price", "require_parameters": True},
            }
        rec = dict(
            episode=ep,
            t=time.time(),
            request=req,
            sent={k: v for k, v in up.items() if k != "messages"},
            text="",
            reasoning="",
            status=None,
            error=None,
            provider=None,
            usage=None,
            cost=0,
            finish=None,
        )
        t0 = time.time()
        try:
            c = http.client.HTTPSConnection(HOST, timeout=90, context=ssl.create_default_context())
            c.request(
                "POST",
                PATH + "/chat/completions",
                json.dumps(up),
                {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
            )
            r = c.getresponse()
            rec["status"] = r.status
            if r.status != 200:
                rec["error"] = r.read(2000).decode("utf-8", "replace")
                return self.reply(r.status, {"error": {"message": rec["error"][:300]}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for line in r:
                self.wfile.write(line)
                self.wfile.flush()
                if line.startswith(b"data: {"):
                    d = json.loads(line[6:])
                    rec["provider"] = d.get("provider") or rec["provider"]
                    if d.get("error"):
                        rec["error"] = json.dumps(d["error"])[:500]
                    for ch in d.get("choices") or []:
                        x = ch.get("delta") or {}
                        rec["text"] += x.get("content") or ""
                        rec["reasoning"] += x.get("reasoning") or x.get("reasoning_content") or ""
                        rec["finish"] = ch.get("finish_reason") or rec["finish"]
                    if d.get("usage"):
                        rec["usage"] = d["usage"]
                        rec["cost"] = d["usage"].get("cost") or 0
        except Exception as e:
            rec["error"] = (rec["error"] or "") + f" {type(e).__name__}: {e}"[:300]
        finally:
            if not UPSTREAM and rec["status"] in (None, 200) and not rec["usage"]:
                rec["cost"], rec["cost_is_a_guess"] = (
                    0.0006,
                    True,
                )  # cut stream: count more than a normal call
            rec["seconds"] = round(time.time() - t0, 2)
            with lock:
                spent[0] += rec["cost"] - RESERVE
                with open(f"{OUT}/{ep}.jsonl", "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class S(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 64


if __name__ == "__main__":
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    s = S(SOCK, H)
    os.chmod(SOCK, 0o666)
    print("listening; spent so far", spent[0], flush=True)
    s.serve_forever()
