"""WebArena-Verified shopping_admin rollouts of the original Qwen3.5-0.8B (frozen v2 prompt/parser).

Observation: a BrowserGym-style tree built in the page. Every visible interactive node gets a
data-bid and a line '[bid] role 'name'', text nodes get 'StaticText'/'heading' lines. This is
an approximation of BrowserGym's AXTree (no bracket indentation, no hidden-node details); its
token counts are reported per decision. Actions run through Playwright on the bids.
Final answer: send_msg_to_user('<answer>') (checked before the frozen parser, see
tiny_eyes.v2_rollouts). Reward: the native webarena-verified evaluator, run on each sample dir.

Run (tunnel to the 2019 Mac on localhost:7780/7781 must be up):
  PYTHONPATH=src HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 \
    runs/v2-smoke/venv/bin/python scripts/v2/webarena_rollouts.py runs/v2-smoke/hf
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_eyes.v2_policy import PROMPT_VERSION, SYSTEM, select_action, user_message  # noqa: E402
from tiny_eyes.v2_rollouts import final_answer, retrieved_data  # noqa: E402

BASE = "http://localhost:7780"
ADMIN_USER, ADMIN_PASS = "admin", "admin1234"
TASKS_JSON = ROOT / "runs" / "v2-wa" / "source" / "tasks.json"
TEMPERATURE = 0.8  # set by --temperature (eval uses 0: greedy)
# TINY_EYES_WA_RUN_ROOT: per-label output root (the native evaluator reads eval_result.json from it)
RUN_ROOT = Path(os.environ.get("TINY_EYES_WA_RUN_ROOT") or ROOT / "runs" / "v2-wa" / "rollouts")
DEFAULT_TASKS = "11,41,62,77,94,112,184,199"
HISTORY_EXCHANGES = 3
GOAL_SUFFIX = ("\nWhen you have the answer, reply with one line that calls send_msg_to_user "
               "with your answer as a single quoted string argument, and nothing else.")
START = BASE + "/admin/admin/dashboard/"

def login(pg):
    pg.goto(BASE + "/admin", wait_until="domcontentloaded", timeout=60000)
    if pg.locator("#username").count():
        pg.fill("#username", ADMIN_USER)
        pg.fill("#login", ADMIN_PASS)
        pg.click("input[type=submit], button[type=submit], .action-login")
        pg.wait_for_load_state("domcontentloaded")


# Runs in the page: assigns data-bid to each visible interactive node and returns the tree.
AX_JS = """() => {
  document.querySelectorAll('[data-bid]').forEach(e => e.removeAttribute('data-bid'));
  const INTER = 'a[href], button, input, select, textarea, [role=button], [role=link], ' +
    '[role=tab], [role=checkbox], [role=radio], [role=menuitem], [role=option]';
  const ROLE = {A: 'link', BUTTON: 'button', SELECT: 'combobox', TEXTAREA: 'textbox'};
  const clean = s => (s || '').replace(/\\s+/g, ' ').trim().slice(0, 300);
  const roleOf = el => {
    if (el.getAttribute('role')) return el.getAttribute('role');
    if (el.tagName === 'INPUT') return ({checkbox: 'checkbox', radio: 'radio', submit: 'button',
      button: 'button'})[el.type] || 'textbox';
    return ROLE[el.tagName] || 'generic';
  };
  const nameOf = el => clean(el.getAttribute('aria-label') || el.getAttribute('title') ||
    (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' ? (el.value || el.placeholder || '')
      : (el.innerText || '')));
  const visible = el => { const s = getComputedStyle(el);
    if (s.display === 'none' || s.visibility === 'hidden') return false;
    const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const out = []; let bid = 0;
  const walk = el => {
    if (el.nodeType !== 1 || ['SCRIPT', 'STYLE', 'NOSCRIPT', 'SVG'].includes(el.tagName) ||
        !visible(el)) return;
    if (el.matches(INTER)) { bid += 1; el.setAttribute('data-bid', String(bid));
      out.push(`[${bid}] ${roleOf(el)} '${nameOf(el)}'`); return; }
    let text = ''; for (const n of el.childNodes) if (n.nodeType === 3) text += n.textContent;
    text = clean(text);
    if (text) out.push(`${/^H[1-6]$/.test(el.tagName) ? 'heading' : 'StaticText'} '${text}'`);
    for (const c of el.children) walk(c);
  };
  walk(document.body);
  return out.join('\\n');
}"""

_CALL = re.compile(r"(\w+)\('([^']*)'(?:,\s*'([^']*)')?\)")


def observe(pg) -> str:
    return pg.evaluate(AX_JS)


def execute(pg, action: str) -> None:
    verb, bid, arg = _CALL.fullmatch(action.strip()).groups()
    loc = pg.locator(f'[data-bid="{bid}"]').first
    if verb == "click":
        loc.click(timeout=5000)
    elif verb == "dblclick":
        loc.dblclick(timeout=5000)
    elif verb == "fill":
        loc.fill(arg, timeout=5000)
    elif verb == "clear":
        loc.fill("", timeout=5000)
    elif verb == "focus":
        loc.focus(timeout=5000)
    elif verb == "hover":
        loc.hover(timeout=5000)
    elif verb == "press":
        loc.press(arg, timeout=5000)
    elif verb == "select_option":
        loc.select_option(arg, timeout=5000)
    else:
        raise ValueError(f"unmapped verb {verb}")
    pg.wait_for_load_state("domcontentloaded")
    pg.wait_for_timeout(300)


def run_episode(browser, task: dict, sample: int, sample_seed: int, sampler,
                max_decisions: int, sample_dir: Path) -> dict:
    tid = task["task_id"]
    t0 = time.time()
    tdir = sample_dir / str(tid)
    tdir.mkdir(parents=True, exist_ok=True)
    ctx = browser.new_context(record_har_path=str(tdir / "network.har"),
                              record_har_content="omit")
    pg = ctx.new_page()
    login(pg)
    pg.goto(START, wait_until="domcontentloaded", timeout=60000)
    goal = task["intent"] + GOAL_SUFFIX
    episode = {"env": "webarena-verified/shopping_admin", "task_id": tid,
               "split": "eval_only", "sample": sample, "prompt_version": PROMPT_VERSION,
               "sample_seed": sample_seed, "temperature": TEMPERATURE, "top_p": 0.95, "goal": goal,
               "decisions": [], "invalid": 0, "answer": None, "terminal_reason": None}
    history: list[dict] = []
    error = None
    answer = None
    for d in range(max_decisions):
        tree = observe(pg)
        url = pg.url
        user = user_message(goal, tree, url, error)
        messages = [{"role": "system", "content": SYSTEM}, *history,
                    {"role": "user", "content": [{"type": "text", "text": user}]}]
        reply, gen_tokens, prompt_tokens = sampler(messages, sample_seed + d)
        item = {"turn": d, "reply": reply, "generated_tokens": gen_tokens,
                "prompt_tokens": prompt_tokens, "ax_chars": len(tree),
                "ax_tokens_est": len(tree) // 4, "url": url}
        ans = final_answer(reply)
        if ans is not None:
            item.update(kind="final_answer", action=f"send_msg_to_user('{ans}')", dropped=[])
            answer = ans
            episode["decisions"].append(item)
            episode["terminal_reason"] = "answered"
            break
        action, dropped = select_action(reply, tree)
        item.update(action=action, dropped=dropped)
        if action == "done()":
            item["kind"] = "done"
            episode["decisions"].append(item)
            episode["terminal_reason"] = "agent_done_no_answer"
            break
        if action is None or action == "get_screenshot()":
            item["kind"] = "invalid"
            result = ("screenshots are not available in this run" if action == "get_screenshot()"
                      else "unsafe_or_invalid")
        else:
            try:
                execute(pg, action)
                item["kind"], result = "native_bid", "Action executed."
            except Exception as e:  # stale BID, hidden element, timeout: a rejected action
                item["kind"], result = "invalid", f"action_error: {type(e).__name__}"
        if item["kind"] == "invalid":
            episode["invalid"] += 1
        error = result if item["kind"] == "invalid" else None
        episode["decisions"].append(item)
        history.extend([{"role": "user", "content": user},
                        {"role": "assistant", "content": reply},
                        {"role": "tool", "content": result}])
        history = history[-3 * HISTORY_EXCHANGES:]
    else:
        episode["terminal_reason"] = "max_decisions"
    ctx.close()  # flushes the HAR
    if answer is not None:
        resp = {"task_type": "RETRIEVE", "status": "SUCCESS",
                "retrieved_data": retrieved_data(answer), "error_details": None}
    else:
        resp = {"task_type": "RETRIEVE", "status": "UNKNOWN_ERROR", "retrieved_data": None,
                "error_details": episode["terminal_reason"]}
    (tdir / "agent_response.json").write_text(json.dumps(resp))
    episode["answer"] = answer
    episode["duration_s"] = round(time.time() - t0, 2)
    return episode


def evaluate(sample_dir: Path, task_ids: list[int]) -> None:
    """Native evaluator: eval_result.json per task dir (score in each file)."""
    subprocess.run([os.environ.get("WA_EVALUATOR") or str(ROOT / "runs/v2-wa/venv/bin/webarena-verified"), "eval-tasks",
                    "--task-ids", ",".join(map(str, task_ids)),
                    "--output-dir", str(sample_dir)],
                   cwd=str(ROOT / "runs" / "v2-wa"), check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="runs/v2-smoke/hf",
                    help="local HF checkpoint (ignored with --model-url)")
    ap.add_argument("--model-url", default=None,
                    help="OpenAI-compatible model server, e.g. http://host.internal:8100/v1 "
                         "(scripts/v2/model_server_up.sh). Token from TINY_EYES_MODEL_TOKEN.")
    ap.add_argument("--model-name", default=None, help="served model id (default: discovered)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--tasks", default=DEFAULT_TASKS)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-decisions", type=int, default=15)
    ap.add_argument("--out", default="results/v2/webarena_rollouts.jsonl")
    args = ap.parse_args()
    source = {t["task_id"]: t for t in json.loads(TASKS_JSON.read_text())}
    task_ids = [int(x) for x in args.tasks.split(",")]
    tasks = [source[t] for t in task_ids]
    from rollout_model import make_sampler
    global TEMPERATURE
    TEMPERATURE = args.temperature
    sampler = make_sampler(args.checkpoint, model_url=args.model_url, model_name=args.model_name,
                           temperature=args.temperature)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p, out.open("w") as f:
        browser = p.chromium.launch(headless=True)
        for sample in range(args.samples):
            sample_dir = RUN_ROOT / f"s{sample}"
            for task in tasks:
                seed = task["task_id"] * 100000 + sample * 997
                ep = run_episode(browser, task, sample, seed, sampler, args.max_decisions,
                                 sample_dir)
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                f.flush()
                print(json.dumps({"tid": task["task_id"], "s": sample, "why": ep["terminal_reason"],
                                  "dec": len(ep["decisions"]), "invalid": ep["invalid"],
                                  "answer": ep["answer"]}), flush=True)
            evaluate(sample_dir, task_ids)
        browser.close()


if __name__ == "__main__":
    main()
