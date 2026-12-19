#!/usr/bin/env python
"""Day-to-day live-web benchmark on the v2 demo pipeline (BrowserGym AXTree, frozen v2 prompt).

One model, greedy decoding, at most 15 decisions per task, live public sites, read-only tasks
from manifests/v2_daytoday_tasks.json. Episodes run through tiny_eyes.v2_demo.episode.run_free_url
unchanged; the only additions are the answer channel (tiny_eyes.v2_daytoday.AnswerCapture: a
send_msg_to_user('<answer>') reply is handed to the loop as done()) and greedy decoding.

Modes:
  run (default)        episodes for --split dev|test|all, appended to the run's jsonl; resumable
  --preflight-sites    browser only, no model: load every start URL, record title and block state
  --report             write the markdown report from the run's jsonl (dev per-task, test aggregate)

Baseline run (waits while another model process is using MPS):
  PYTHONPATH=src HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 \\
    runs/v2-smoke/venv/bin/python scripts/v2/daytoday_bench.py --run-name baseline \\
    --model-dir runs/v2-smoke/hf --model-name qwen3.5-0.8b-original
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tiny_eyes.v2_daytoday import (AnswerCapture, chat_record, goal_text, is_blocked, judge,  # noqa: E402
                                   load_manifest, tasks_for, validate_manifest)
from tiny_eyes.v2_demo.episode import EpisodeConfig, run_free_url  # noqa: E402
from tiny_eyes.v2_demo.generate import HFGenerator  # noqa: E402
from tiny_eyes.v2_policy import PROMPT_VERSION, TOOLS_MODE  # noqa: E402

OBS_VERSION = "v2_demo v2_obs.flatten_tree (BrowserGym flatten + clickable generics) + compress_observation"
# Every file that decides what the model sees or how an episode runs. The working tree is shared
# with other agents, so the run records a hash of these files and a copy of them.
PIPELINE_FILES = ["src/tiny_eyes/v2_demo/episode.py", "src/tiny_eyes/v2_demo/browser.py",
                  "src/tiny_eyes/v2_demo/generate.py", "src/tiny_eyes/v2_demo/trajectory.py",
                  "src/tiny_eyes/v2_policy.py", "src/tiny_eyes/v2_model_client.py", "src/tiny_eyes/v2_prompt_variants.py",
                  "src/tiny_eyes/v2_rollouts.py", "src/tiny_eyes/v2_daytoday.py", "src/tiny_eyes/v2_obs.py",
                  "scripts/v2/daytoday_bench.py", "manifests/v2_daytoday_tasks.json"]


def pipeline_fingerprint() -> str:
    digest = hashlib.sha256()
    for rel in PIPELINE_FILES:
        path = ROOT / rel
        digest.update(rel.encode() + b"\0" + (path.read_bytes() if path.exists() else b"<missing>"))
    return digest.hexdigest()[:16]


PIPELINE_SHA = pipeline_fingerprint()


def snapshot_pipeline(out: Path, run_name: str) -> Path:
    dest = out / f"{DATE}_daytoday_{run_name}_pipeline"
    for rel in PIPELINE_FILES:
        src = ROOT / rel
        if src.exists():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
    return dest
TRAJ_ROOT = ROOT / "runs" / "v2-demo" / "trajectories"
DATE = "2026-11-24"
# Processes that hold a model on this Mac. We wait for them before loading ours (one MPS model).
BUSY_MARKERS = ("runs/v2-smoke/hf", "runs/weights", "tiny_eyes.v2_demo", "llama-server", "llama.cpp",
                "miniwob_screen.py", "webarena_rollouts.py", "webshop_rollouts.py",
                "rollout_model.py", "run_grpo", "image_action_probe.py", "vllm serve",
                "tiny_eyes.train")
SELF_MARKERS = ("daytoday_bench",)


class GreedyHFGenerator(HFGenerator):
    """Use the demo's two-stage thinking and action budget with greedy decoding."""

    sampling = {"do_sample": False}


def busy_processes() -> list[str]:
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    me = os.getpid()
    hits = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) == me or any(m in cmd for m in SELF_MARKERS):
            continue
        if any(m in cmd for m in BUSY_MARKERS):
            hits.append(f"{pid} {cmd[:140]}")
    return hits


def wait_for_model_slot(max_minutes: float) -> None:
    deadline = time.time() + max_minutes * 60
    announced = False
    while True:
        hits = busy_processes()
        if not hits:
            if announced:
                print("[wait] model slot free, starting", flush=True)
            return
        if time.time() > deadline:
            raise SystemExit(f"another model process still running after {max_minutes} min: {hits}")
        if not announced:
            print("[wait] another model process is using this Mac; waiting:\n  "
                  + "\n  ".join(hits), flush=True)
            announced = True
        time.sleep(60)


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 1) if values else None


def run_one(task: dict, *, generator, args, chromium: str | None) -> dict:
    answer_task = task["kind"] == "answer"
    capture = AnswerCapture(generator, enable_thinking=args.enable_thinking, answer_task=answer_task)
    goal = (task["goal"] + "\nFinish by calling answer with the requested text."
            if TOOLS_MODE and answer_task else goal_text(task))
    seen = {"invalid": 0, "action_errors": 0, "urls": [], "actions": [], "llm_s": 0.0}

    def emit(kind, **data):
        if kind == "observation" and data.get("url"):
            seen["urls"].append(data["url"])
        elif kind == "decision":
            seen["invalid"] += 0 if data.get("valid") else 1
            seen["actions"].append(data.get("action"))
            seen["llm_s"] += data.get("llm_s", 0.0)
        elif kind == "step" and data.get("action_error"):
            seen["action_errors"] += 1

    cfg = EpisodeConfig(url=task["start_url"], goal=goal,
                        run_id=f"daytoday-{args.run_name}-{task['id']}", model=args.model_name,
                        max_steps=args.max_decisions, max_new_tokens=args.max_new_tokens,
                        seed=args.seed, screenshot_policy=args.screenshot_policy,
                        enable_thinking=args.enable_thinking)
    started = time.perf_counter()
    error = None
    summary: dict = {}
    try:
        summary = run_free_url(cfg, capture, emit=emit, stop=threading.Event(),
                               trajectory_root=TRAJ_ROOT, chromium_path=chromium)
    except Exception as exc:  # infrastructure failure: record it and keep the run going
        error = f"{type(exc).__name__}: {exc}"[:300]
        outcome = "robots-blocked" if isinstance(exc, PermissionError) else "runner-error"
        summary = {"outcome": outcome, "final_url": None, "final_title": None}
    wall = time.perf_counter() - started
    verdict = judge(task, answer=capture.answer, final_url=summary.get("final_url"),
                    final_title=summary.get("final_title"), outcome=summary.get("outcome"),
                    invalid=seen["invalid"], action_errors=seen["action_errors"],
                    urls_seen=seen["urls"])
    if error:
        verdict.update(tag="runner-error", success=False)
    elif is_blocked(summary.get("final_url"), summary.get("final_title")):
        verdict.update(tag="site-blocked", success=False)
    elif "context window" in str(summary.get("outcome")):
        verdict.update(tag="context-overflow", success=False)
    record = {"task_id": task["id"], "split": task["split"], "site": task["site"],
            "kind": task["kind"], "answer_type": task["answer_type"],
            "start_url": task["start_url"], "run": args.run_name, "model": args.model_name,
            "model_dir": args.model_dir, "served_model": args.served_model, "prompt_version": PROMPT_VERSION,
            "obs_version": OBS_VERSION, "pipeline_sha": PIPELINE_SHA, "decoding": "greedy",
            "seed": args.seed, "harness": os.getenv("TINY_EYES_RELIABILITY", "legacy"),
            "blocked_repeats": summary.get("blocked_repeats", 0), "lookups": summary.get("lookups", 0),
            "max_decisions": args.max_decisions, "max_new_tokens": args.max_new_tokens,
            "screenshot_policy": args.screenshot_policy,
            "enable_thinking": args.enable_thinking, "answer": capture.answer,
            "success": verdict["success"], "tag": verdict["tag"],
            "secondary": verdict["secondary"], "visited_target": verdict["visited_target"],
            "done": verdict["done"], "outcome": summary.get("outcome"),
            "decisions": summary.get("steps", len(seen["actions"])),
            "thinking_token_counts": capture.thinking_tokens,
            "thinking_tokens": sum(capture.thinking_tokens),
            "forced_close_decisions": capture.forced_close_decisions,
            "forced_close_share": (capture.forced_close_decisions / len(capture.thinking_tokens)
                                   if capture.thinking_tokens else 0),
            "invalid": summary.get("invalid", seen["invalid"]), "action_errors": seen["action_errors"],
            "final_url": summary.get("final_url"), "final_title": summary.get("final_title"),
            "wall_s": round(wall, 2), "llm_s": round(seen["llm_s"], 2),
            "prompt_tokens_mean": mean(capture.prompt_tokens),
            "obs_tokens_mean": mean(capture.user_tokens),
            "actions": seen["actions"], "replies": capture.replies, "error": error}
    if args.record_messages:  # full chat (trees, screenshots, thoughts) for scripts/v2/build_sft_data.py
        record.update(task=f"live/{task['id']}", reward=float(verdict["success"]),
                      messages=chat_record(capture.messages), tools=capture.tools,  # messages: v2_propose judge
                      decision_chats=[{"messages": chat_record(d["messages"]), "reply": d["reply"],
                                       "forced_close": d["forced_close"]} for d in capture.decisions])
    return record


def preflight_sites(manifest: dict, args, chromium: str | None) -> None:
    from tiny_eyes.v2_demo.browser import BrowserSession

    urls: dict[str, list[str]] = {}
    for task in tasks_for(manifest, args.split):
        urls.setdefault(task["start_url"], []).append(task["id"])
    rows = []
    for url, ids in urls.items():
        try:
            session = BrowserSession(url, "site preflight", chromium_path=chromium)
        except PermissionError as exc:  # robots.txt refuses it: blocked, keep going
            row = {"start_url": url, "tasks": ids, "blocked": True, "error": str(exc)}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            continue
        try:
            obs = session.observe()
            row = {"start_url": url, "tasks": ids, "final_url": obs.url, "title": obs.title,
                   "blocked": is_blocked(obs.url, obs.title), "ax_lines": obs.ax_lines,
                   "ax_chars": len(obs.tree), "error": obs.error or None}
        except Exception as exc:
            row = {"start_url": url, "tasks": ids, "error": f"{type(exc).__name__}: {exc}"[:300]}
        finally:
            session.close()
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    path = ROOT / args.out_dir / f"{DATE}_daytoday_site_preflight.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    print(f"wrote {path}", flush=True)


def _rate(rows: list[dict]) -> str:
    return f"{sum(r['success'] for r in rows)}/{len(rows)}" if rows else "0/0"


def write_report(jsonl: Path, md: Path, run_name: str) -> None:
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line]
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    lines = [
        f"# Day-to-day live-web bench — {run_name} — {DATE}",
        "",
        f"Greedy, one session per task, harness {rows[0].get('harness', 'legacy')}, "
        f"seed {rows[0].get('seed', 0)}, screenshot policy {rows[0]['screenshot_policy']}, "
        f"{rows[0]['max_decisions']} decisions, {rows[0]['max_new_tokens']} token budget. "
        "Answers use the task checker. Navigation uses the final address." if rows else "No data.",
        "",
        f"Observation version: {rows[0]['obs_version'] if rows else '—'}. Pipeline fingerprint "
        f"`{rows[0].get('pipeline_sha', '—') if rows else '—'}`. "
        f"Model `{rows[0]['model'] if rows else '—'}` "
        f"(`{(rows[0].get('served_model') or rows[0]['model_dir']) if rows else '—'}`).",
        "",
        "Single trial per task: a diagnostic sample, not a success rate. Live sites can change "
        "between runs; a changed answer shows up as a failure tagged `wrong-answer`/`premature-done`.",
        "",
        "## Dev tasks (per-task)",
        "",
        "| id | site | kind | success | decisions | wall s | prompt tok/decision | observation tok | failure tag | secondary | answer / final URL |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in dev:
        shown = r["answer"] if r["kind"] == "answer" else (r["final_url"] or "")
        lines.append(f"| {r['task_id']} | {r['site']} | {r['kind']} | "
                     f"{'✓' if r['success'] else '✗'} | {r['decisions']} | {r['wall_s']} | "
                     f"{r['prompt_tokens_mean']} | {r['obs_tokens_mean']} | {r['tag']} | "
                     f"{', '.join(r['secondary']) or '—'} | {str(shown)[:80].replace('|', '/')} |")
    lines += ["", f"Dev success: **{_rate(dev)}**; mean decisions {mean([r['decisions'] for r in dev])}; "
              f"mean wall {mean([r['wall_s'] for r in dev])} s; mean prompt tokens/decision "
              f"{mean([r['prompt_tokens_mean'] for r in dev])}; mean observation tokens "
              f"{mean([r['obs_tokens_mean'] for r in dev])}.", ""]
    lines += ["## Test tasks (aggregate only)", "",
              "Per-task test results are kept in the jsonl and are not reported here.", "",
              f"- Test success: **{_rate(test)}**",
              f"- answer tasks: {_rate([r for r in test if r['kind'] == 'answer'])}; navigation tasks: "
              f"{_rate([r for r in test if r['kind'] == 'navigation'])}",
              f"- mean decisions {mean([r['decisions'] for r in test])}; mean wall "
              f"{mean([r['wall_s'] for r in test])} s; mean prompt tokens/decision "
              f"{mean([r['prompt_tokens_mean'] for r in test])}; mean observation tokens "
              f"{mean([r['obs_tokens_mean'] for r in test])}", ""]
    lines += ["## Failure tags (counts)", "", "| tag | dev | test |", "|---|---|---|"]
    dev_tags = Counter(r["tag"] for r in dev if not r["success"])
    test_tags = Counter(r["tag"] for r in test if not r["success"])
    for tag in sorted(set(dev_tags) | set(test_tags)):
        lines.append(f"| {tag} | {dev_tags.get(tag, 0)} | {test_tags.get(tag, 0)} |")
    if not (dev_tags or test_tags):
        lines.append("| (none) | 0 | 0 |")
    secondary = Counter(s for r in rows for s in r["secondary"])
    lines += ["", "Secondary tags (all tasks): " + (", ".join(f"{k} {v}" for k, v in secondary.items())
                                                   or "none"), ""]
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {md}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "manifests" / "v2_daytoday_tasks.json"))
    ap.add_argument("--split", choices=["dev", "test", "train", "all"], default="all")
    ap.add_argument("--only", default="", help="comma-separated task ids (debugging)")
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--seed", type=int, default=0, help="session identifier for paired greedy runs")
    ap.add_argument("--model-name", default="qwen3.5-0.8b-original")
    ap.add_argument("--model-dir", default="runs/v2-smoke/hf")
    ap.add_argument("--model-url", default=None,
                    help="OpenAI-compatible model server, e.g. http://host.internal:8100/v1 "
                         "(scripts/v2/model_server_up.sh); greedy decoding. Token from "
                         "TINY_EYES_MODEL_TOKEN. Replaces --model-dir.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-decisions", type=int, default=15)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--thinking", choices=["true", "false"],
                    default=os.environ.get("PILOT_ENABLE_THINKING", "false").lower(),
                    help="whether to enable Qwen thinking (default: PILOT_ENABLE_THINKING)")
    ap.add_argument("--screenshot-policy", default="initial+on_demand")
    ap.add_argument("--out-dir", default="results/v2")
    ap.add_argument("--wait-minutes", type=float, default=240)
    ap.add_argument("--status-seconds", type=int, default=300)
    ap.add_argument("--chromium-path", default=None)
    ap.add_argument("--preflight-sites", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--record-messages", action="store_true",
                    help="store the final chat (judge) + each decision's exact prompt and reply (SFT input; large)")
    args = ap.parse_args(argv)
    args.enable_thinking = args.thinking == "true"
    if args.max_new_tokens is None:
        args.max_new_tokens = int(os.environ.get(
            "PILOT_MAX_NEW_TOKENS", "512" if args.enable_thinking else "256"))

    manifest = load_manifest(args.manifest)
    problems = validate_manifest(manifest)
    if problems:
        raise SystemExit("manifest invalid:\n  " + "\n  ".join(problems))
    from tiny_eyes.v2_demo.browser import find_chromium

    chromium = args.chromium_path or find_chromium()
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / f"{DATE}_daytoday_{args.run_name}.jsonl"
    if args.report:
        write_report(jsonl, out / f"{DATE}_daytoday_{args.run_name}.md", args.run_name)
        return
    if args.preflight_sites:
        preflight_sites(manifest, args, chromium)
        return

    print(f"pipeline fingerprint {PIPELINE_SHA}", flush=True)
    tasks = tasks_for(manifest, args.split)
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    done_ids = set()
    previous_models = set()
    if jsonl.exists():
        expected = dict(pipeline_sha=PIPELINE_SHA, seed=args.seed, model=args.model_name,
                        model_dir=args.model_dir, prompt_version=PROMPT_VERSION,
                        max_new_tokens=args.max_new_tokens, max_decisions=args.max_decisions,
                        enable_thinking=args.enable_thinking, screenshot_policy=args.screenshot_policy,
                        harness=os.getenv("TINY_EYES_RELIABILITY", "legacy"))
        for line in jsonl.read_text().splitlines():
            row = json.loads(line)
            if any(row.get(k) != v for k, v in expected.items()):
                raise SystemExit("Existing run uses a different protocol. Choose a new --run-name.")
            previous_models.add(row["served_model"])
            done_ids.add(row["task_id"])
    tasks = [t for t in tasks if t["id"] not in done_ids]
    if not tasks:
        print("nothing to run (all selected tasks already recorded in this run)", flush=True)
        return

    args.served_model = None
    if args.model_url:  # the shared model server: no local MPS model, so no slot to wait for
        from tiny_eyes.v2_model_client import ModelClient, RemoteGenerator, api_key_from_env

        client = ModelClient(args.model_url, api_key=api_key_from_env())
        args.served_model = client.served_model()
        if TOOLS_MODE and (not args.enable_thinking or not client._is_vllm()):
            raise SystemExit("Native tools need --thinking true and vLLM")
        generator = RemoteGenerator(client, temperature=0.0, top_p=1.0,
                                    enable_thinking=args.enable_thinking)
        print(f"model server {client.base_url} serving {client.served_model()}; {len(tasks)} tasks",
              flush=True)
    else:
        wait_for_model_slot(args.wait_minutes)
        model_dir = args.model_dir if os.path.isabs(args.model_dir) else str(ROOT / args.model_dir)
        generator = GreedyHFGenerator(model_dir, device=args.device,
                                      enable_thinking=args.enable_thinking)
        print(f"model loaded: {model_dir} on {generator.device}; {len(tasks)} tasks", flush=True)

    if previous_models and previous_models != {args.served_model}:
        raise SystemExit("Existing run used a different server model")
    snapshot_pipeline(out, args.run_name)
    started = time.time()
    last_status = started
    finished = 0
    for task in tasks:
        record = run_one(task, generator=generator, args=args, chromium=chromium)
        with jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        finished += 1
        if task["split"] == "dev":
            print(f"{task['id']} {'ok' if record['success'] else 'FAIL'} tag={record['tag']} "
                  f"decisions={record['decisions']} wall={record['wall_s']}s", flush=True)
        else:
            print(f"test episode {finished}/{len(tasks)} finished", flush=True)
        if time.time() - last_status >= args.status_seconds:
            rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line]
            print(f"[status] {len(rows)} episodes recorded, successes {sum(r['success'] for r in rows)}, "
                  f"elapsed {round((time.time() - started) / 60, 1)} min", flush=True)
            last_status = time.time()
    rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line]
    print(f"[done] {len(rows)} episodes recorded in {jsonl}", flush=True)


if __name__ == "__main__":
    main()
