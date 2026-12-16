"""Score stop/continue decisions on prompt-only rows (build_sft_data.py --done-sft writes stop_eval.jsonl).

  TINY_EYES_ACTION_FORMAT=tools PILOT_ENABLE_THINKING=true stop_eval.py URL runs/done-sft/stop_eval.jsonl [--model NAME]

One greedy reply per row. Reports correct stops, premature stops (done() at a "continue" row),
continues at "stop" rows, and unparsable replies.
"""
import argparse
import base64
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tiny_eyes.v2_model_client import ModelClient, api_key_from_env
from tiny_eyes.v2_policy import tool_call_to_action


def wire(messages):
    return [m if isinstance(m["content"], str) else {**m, "content": [
        {"type": "image", "png": base64.b64decode(p["png_b64"])} if p["type"] == "image" else p
        for p in m["content"]]} for m in messages]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url")
    ap.add_argument("data")
    ap.add_argument("--model")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    def ask(row):  # one client per row: tools differ between rows
        client = ModelClient(args.url, model=args.model, api_key=api_key_from_env())
        client.tools = row["tools"]
        reply = client.chat(wire(row["messages"]), temperature=0.0, top_p=1.0).choices[0].text
        return row, tool_call_to_action(reply.split("</think>")[-1])

    counts = Counter()
    rows = [json.loads(line) for line in open(args.data)]
    for row, action in ThreadPoolExecutor(args.workers).map(ask, rows):
        stop = action == "done()"
        key = ("invalid" if action is None else
               {("stop", True): "correct_stop", ("stop", False): "missed_stop",
                ("continue", True): "premature_stop", ("continue", False): "correct_continue"}[
                   row["expected"], stop])
        counts[key] += 1
        if "kind" in row:  # v3 rows: open_product / open_search / buy_product
            counts[f"{row['kind']}/{key}"] += 1
        print(row["task"], row.get("kind", row["expected"]), action, flush=True)
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    main()
