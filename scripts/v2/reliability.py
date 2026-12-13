"""Paired task-level reliability. One suite per invocation, no model or network."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tiny_eyes import v2_eval_table as ev


def read_panel(files, suite, k, expected):
    rows = defaultdict(dict)
    protocols = set()
    models = set()
    for file in files:
        for r in ev.load_jsonl(Path(file)):
            if suite == "live":
                task, trial = (r["split"], r["task_id"]), r["seed"]
                episode = ev.daytoday_episode(r)
            elif suite == "miniwob":
                task, trial = (r["task"], r["seed"]), r["group_index"]
                episode = ev.miniwob_episode(r)
            else:
                task, trial = (r["split"], r["task_id"]), r["sample"]
                episode = ev.webshop_episode(r)
            if episode.completed:
                protocols.add(tuple(r.get(key) for key in (
                    "prompt_version", "temperature", "enable_thinking", "screenshot_policy",
                    "max_decisions", "max_new_tokens", "pipeline_sha", "fault", "history",
                    "transport", "top_p", "generator")))
                models.add((r.get("model"), r.get("served_model"), r.get("harness")))
                if suite != "live" and k > 1 and not r.get("temperature"):
                    raise ValueError("use sampled trials for a repeated static panel")
            if trial in rows[task]:
                raise ValueError(f"duplicate trial {task} {trial}")
            # A partial purchase is a useful graded score but not a perfect completion.
            win = r["reward"] >= .999 if suite == "webshop" and episode.completed else episode.success
            rows[task][trial] = (episode.completed and win, episode, r)
    if expected <= 0 or k <= 0 or len(rows) != expected or any(set(trials) != set(range(k)) for trials in rows.values()):
        raise ValueError(f"expected {expected} tasks each with trial indices 0 through {k-1}")
    if suite != "live" and k > 1:
        for trials in rows.values():
            seeds = [r.get("sample_seed") for _, e, r in trials.values() if e.completed]
            if None in seeds or len(seeds) != len(set(seeds)):
                raise ValueError("missing or repeated sampling seeds")
    if len(protocols) != 1 or len(models) != 1:
        raise ValueError("mixed protocols, checkpoints or harnesses, or no scored rows")
    return rows, protocols.pop()


def summarize(rows):
    trials = [t for group in rows.values() for t in group.values()]
    scored = [r for _, e, r in trials if e.completed]
    rewards = [r["reward"] for r in scored if "reward" in r]
    faults = [r for r in scored if r.get("fault")]
    # A valid page action within two decisions measures recovery of control, not task success.
    regained = sum(any(a.get("kind") in {"native_bid", "click_xy"} and not a.get("rejected")
                       for a in [step for step in r["actions"] if not step.get("injected")][:2])
                   for r in faults)
    return dict(faults_scored=len(faults), valid_action_within_two=regained,
                tasks=len(rows), scheduled=len(trials), scored=len(scored),
                first=mean(group[0][0] for group in rows.values()),
                pass_all=mean(all(t[0] for t in g.values()) for g in rows.values()),
                pass_any=mean(any(t[0] for t in g.values()) for g in rows.values()),
                overflows=sum(e.context_overflow for _, e, _ in trials),
                blocked_repeats=sum(r.get("blocked_repeats", 0) for r in scored),
                premature_done=sum(r.get("done", False) and not r["success"] for r in scored),
                mean_reward=mean(rewards) if rewards else None,
                perfect=sum(r >= .999 for r in rewards) if rewards else None,
                zeros=rewards.count(0) if rewards else None,
                failures=dict(Counter(r.get("tag", "unscored") for _, e, r in trials if not e.completed)))


def compare(left, right):
    a, protocol = left
    b, other = right
    if a.keys() != b.keys() or protocol != other:
        raise ValueError("unpaired tasks or incompatible protocols")
    counts = Counter()
    for key in a:
        if a[key].keys() != b[key].keys():
            raise ValueError("unpaired trials")
        for trial in a[key]:
            left_row, right_row = a[key][trial][2], b[key][trial][2]
            if a[key][trial][1].completed and b[key][trial][1].completed:
                if left_row.get("sample_seed") != right_row.get("sample_seed"):
                    raise ValueError("mismatched sampling seeds")
        if not all(t[1].completed for g in (a, b) for t in g[key].values()):
            counts["unscored"] += 1
            continue
        before, after = (all(t[0] for t in g[key].values()) for g in (a, b))
        counts["tie" if before == after else "win" if after else "loss"] += 1
    return dict(control=summarize(a), candidate=summarize(b), paired_all=dict(counts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=["live", "miniwob", "webshop"], required=True)
    ap.add_argument("--expected", type=int, required=True, help="number of distinct tasks or task/seed pairs")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--control", nargs="+", required=True)
    ap.add_argument("--candidate", nargs="+", required=True)
    args = ap.parse_args()
    panels = [read_panel(files, args.suite, args.k, args.expected) for files in (args.control, args.candidate)]
    print(json.dumps(compare(*panels), indent=2))
