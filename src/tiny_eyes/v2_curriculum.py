"""Curriculum screening -> sampling manifest for the v2 GRPO pilot. Pure functions; no network, no GPU.

A GRPO group is the set of rollouts of one prompt. Per environment:
  MiniWoB   (task, seed): miniwob_screen.py writes group_size rollouts per (task, seed)
  WebShop   goal:         webshop_rollouts.py writes `samples` rollouts per goal (one group per goal)
  WebArena  task:         webarena_rollouts.py writes `samples` rollouts per task (one group per task)

A group is all_success when every rollout succeeded, all_fail when none did, mixed otherwise. Only
mixed groups carry reward variance. A task with no mixed group is dropped from training.

Success: MiniWoB result.reward > 0; WebShop reward > 0; WebArena: the native evaluator's score >= 1
(its JSONL has no reward; scores come from <root>/s<sample>/<task>/eval_result.json).

Mixture (owner plan): MiniWoB 50% / WebShop 35% / WebArena 15%. An environment that cannot be trained
today, or has no mixed group, is removed and its share is re-normalised over the admitted ones; the
manifest records that in `reallocated_from`, it is never silent. WebArena is eval-only by policy
(manifests/v2_webarena_tasks.json): it never gets a training share, so its 15% is always reallocated.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping

from tiny_eyes.v2_rollouts import reward_key

ENVS = ("miniwob", "webshop", "webarena")
TARGET_MIX = {"miniwob": 0.50, "webshop": 0.35, "webarena": 0.15}
# What the v2 GRPO loop can train today; WebArena stays evaluation-only by policy.
TRAINABLE = ("miniwob", "webshop")
NOT_TRAINABLE_REASON = {
    "webshop": "WebShop environment is unavailable",
    "webarena": "eval-only by policy: WebArena-Verified is the scoring set, no training pool",
}


def family_of(task: str) -> str:
    return task.split("miniwob.", 1)[-1] if "miniwob." in task else task


def success(env: str, ep: Mapping, scores: Mapping | None = None) -> bool:
    if env == "miniwob":
        return float((ep.get("result") or {}).get("reward", 0) or 0) > 0
    if env == "webshop":
        return float(ep.get("reward", 0) or 0) > 0
    if env == "webarena":
        return float((scores or {}).get((int(ep["task_id"]), int(ep["sample"])), 0.0)) >= 1.0
    raise ValueError(f"unknown env: {env}")


def task_key(env: str, ep: Mapping) -> str:
    if env == "miniwob":
        return ep["task"]
    if env == "webshop":
        return f"webshop/goal{ep['task_id']}"
    return f"webarena/{ep['task_id']}"


def _group_key(env: str, ep: Mapping) -> str:
    return f"seed{ep['seed']}" if env == "miniwob" else "all"  # webshop/webarena: one group per task


def classify(outcomes: list) -> str:
    """Outcomes are bools, or rounded native rewards for graded WebShop: mixed iff >=2 distinct values."""
    if len(set(outcomes)) > 1:
        return "mixed"
    return "all_success" if outcomes and outcomes[0] else "all_fail"


def screen(episodes: Mapping[str, Iterable[Mapping]], scores: Mapping | None = None,
           dropped: list | None = None) -> dict:
    """{env: {task_key: {family, rollouts, success_rate, groups: {all_success, all_fail, mixed}}}}

    A (task, group) with an unscored row (infra error, overflow, error, no reward) is dropped whole
    and its (env, task, group) appended to `dropped` (and printed) so it can be re-run.
    Fault-injected rows raise."""
    buckets: dict[str, dict[str, dict[str, list]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    bad: set[tuple[str, str, str]] = set()
    for env, rows in episodes.items():
        for ep in rows:
            if env in TRAINABLE and ep.get("fault"):
                raise ValueError(f"Fault-injected {env} row. Re-screen before building curriculum.")
            outcome = (ep.get("result") or {}) if env == "miniwob" else ep
            ident = (env, task_key(env, ep), _group_key(env, ep))
            if env in TRAINABLE and (ep.get("infra_error") or outcome.get("context_overflow")
                                     or outcome.get("error") or outcome.get("reward") is None):
                bad.add(ident)
                continue
            buckets[env][ident[1]][ident[2]].append(
                reward_key(ep.get("reward", 0)) if env == "webshop" else success(env, ep, scores))
    for env, key, group in sorted(bad):
        print(f"dropped unscored group: {env} {key} {group}", file=sys.stderr)
        groups = buckets.get(env, {}).get(key, {})
        groups.pop(group, None)
        if not groups:
            buckets.get(env, {}).pop(key, None)
    if dropped is not None:
        dropped.extend(sorted(bad))
    out: dict[str, dict] = {}
    for env, tasks in buckets.items():
        out[env] = {}
        for key, groups in sorted(tasks.items()):
            flat = [s for g in groups.values() for s in g]
            counts = {"all_success": 0, "all_fail": 0, "mixed": 0}
            for outcomes in groups.values():
                counts[classify(outcomes)] += 1
            out[env][key] = {
                "family": family_of(key) if env == "miniwob" else key,
                "rollouts": len(flat),
                "success_rate": round(sum(map(bool, flat)) / len(flat), 4) if flat else None,
                "groups": counts,
            }
    return out


def load_episodes(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_webarena_scores(root: Path) -> dict[tuple[int, int], float]:
    """{(task_id, sample): score} from <root>/s<sample>/<task>/eval_result.json (native evaluator)."""
    scores: dict[tuple[int, int], float] = {}
    for f in Path(root).glob("s*/*/eval_result.json"):
        sample, task = int(f.parent.parent.name[1:]), int(f.parent.name)
        scores[(task, sample)] = float(json.loads(f.read_text()).get("score", 0.0) or 0.0)
    return scores


def build_manifest(screened: Mapping[str, Mapping[str, Mapping]], *, run: str, created: str,
                   candidates: Mapping[str, Iterable[str]] | None = None,
                   target: Mapping[str, float] = TARGET_MIX, trainable: Iterable[str] = TRAINABLE,
                   min_mixed: int = 1, max_success: float = 1.0) -> dict:
    """The sampling manifest. Raises ValueError when no environment is admitted (nothing to train)."""
    candidates = candidates or {}
    trainable = set(trainable)
    tasks: list[dict] = []
    for env in ENVS:
        screened_env = screened.get(env, {})
        keys = sorted(set(screened_env) | set(candidates.get(env, ())))
        for key in keys:
            info = screened_env.get(key)
            row = {"env": env, "task": key, "family": (info or {}).get("family", family_of(key)),
                   "rollouts": (info or {}).get("rollouts", 0),
                   "success_rate": (info or {}).get("success_rate"),
                   "groups": (info or {}).get("groups", {"all_success": 0, "all_fail": 0, "mixed": 0}),
                   "weight": 0.0}
            if info is None:
                row.update(status="unscreened", reason="no screening rollouts yet")
            elif row["groups"]["mixed"] < min_mixed:
                why = "all_success" if row["groups"]["all_success"] and not row["groups"]["all_fail"] else (
                    "all_fail" if row["groups"]["all_fail"] and not row["groups"]["all_success"] else "no groups")
                row.update(status="dropped_no_variance", reason=f"no mixed group ({why})")
            elif env == "webarena":  # eval-only by policy, whatever `trainable` says
                row.update(status="eval_only", reason=NOT_TRAINABLE_REASON["webarena"])
            # near-solved MiniWoB: little GRPO signal. Not WebShop: its success_rate is the purchase rate, and a
            # goal bought 8/8 times can still have graded-reward variance (options, attributes).
            elif env == "miniwob" and max_success < 1.0 and (row["success_rate"] or 0) >= max_success:
                row.update(status="dropped_easy", reason=f"success >= {max_success}")
            elif env in trainable:
                row.update(status="train", reason=f"{row['groups']['mixed']} mixed group(s)")
            else:
                row.update(status="blocked", reason=NOT_TRAINABLE_REASON.get(env, "env not trainable"))
            tasks.append(row)

    admitted = sorted({t["env"] for t in tasks if t["status"] == "train"}, key=ENVS.index)
    if not admitted:
        raise ValueError("no environment has a trainable task with reward variance: nothing to train")
    total = sum(target[env] for env in admitted)
    share = {env: target[env] / total for env in admitted}
    reallocated = {env: round(target[env], 4) for env in ENVS if env not in admitted}
    n_train = {env: sum(1 for t in tasks if t["env"] == env and t["status"] == "train") for env in admitted}
    # MiniWoB: sample by learnability p(1-p) of the screen success rate, highest at p=0.5 (GRPO gets no signal
    # from tasks always or never solved). Foster et al. 2025 "Learning to Reason at the Frontier of
    # Learnability" (arXiv:2502.12272), after Prioritized Level Replay (Jiang et al. 2020, arXiv:2010.03934).
    # Other envs stay uniform: WebShop's success_rate is a purchase rate, not task success.
    def learnability(t: dict) -> float:
        p = t["success_rate"] or 0.0
        return p * (1 - p) if t["env"] == "miniwob" else 1.0
    mass = {env: sum(learnability(t) for t in tasks if t["env"] == env and t["status"] == "train") for env in admitted}
    for t in tasks:
        if t["status"] == "train":
            m = mass[t["env"]]
            t["weight"] = round(share[t["env"]] * (learnability(t) / m if m else 1 / n_train[t["env"]]), 6)
    achieved = {env: round(share.get(env, 0.0), 4) for env in ENVS}
    summary = {env: {s: sum(1 for t in tasks if t["env"] == env and t["status"] == s)
                     for s in ("train", "dropped_no_variance", "dropped_easy", "eval_only", "blocked", "unscreened")}
               for env in ENVS}
    return {"name": f"v2_curriculum_{run}", "run": run, "created": created,
            "target_mix": {env: target[env] for env in ENVS}, "achieved_mix": achieved,
            "reallocated_from": reallocated, "min_mixed_groups": min_mixed, "max_success": max_success,
            "trainable_envs": sorted(trainable), "summary": summary, "tasks": tasks,
            "policy": ("Only tasks with reward variance (mixed groups) train. Eval sets are never sampled "
                       "here: test families and WebArena tasks are reserved for frozen evaluation.")}


def render_markdown(manifest: Mapping) -> str:
    lines = [f"# Curriculum screen -> sampling manifest: {manifest['run']}", "",
             f"Target mix: {_mix(manifest['target_mix'])}. Achieved: {_mix(manifest['achieved_mix'])}.",
             f"Max success: {manifest.get('max_success', 1.0)} (tasks at or above are dropped_easy).",
             f"Reallocated away from: {_mix(manifest['reallocated_from']) or 'none'}.", "",
             "| env | task | rollouts | success | all-success | all-fail | mixed | status | weight | reason |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for t in manifest["tasks"]:
        g = t["groups"]
        rate = "-" if t["success_rate"] is None else f"{t['success_rate']:.2f}"
        lines.append(f"| {t['env']} | {t['family']} | {t['rollouts']} | {rate} | {g['all_success']} | "
                     f"{g['all_fail']} | {g['mixed']} | {t['status']} | {t['weight']:.4f} | {t['reason']} |")
    return "\n".join(lines) + "\n"


def _mix(d: Mapping[str, float]) -> str:
    return ", ".join(f"{env} {100 * v:.0f}%" for env, v in d.items() if v)


def miniwob_candidates(manifest: Mapping) -> list[str]:
    """Train + pending re-screen families of a MiniWoB manifest. Test families are never candidates."""
    test = {e["task_id"] for e in manifest.get("test", [])}
    names = [e["task_id"] for e in manifest.get("train", [])]
    names += [e.get("task_id") or f"browsergym/miniwob.{e['family']}"
              for e in manifest.get("pending_v3_rescreen", [])]
    return sorted({n for n in names if n not in test})


def reweight(manifest: Mapping, rows: Iterable[Mapping], *, unseen: float = 0.5, perfect: float = 2.0,
             floor: float = 0.1) -> dict:
    """Reweight a manifest's train tasks from training rollouts (task, seed, split, env_type, reward).

    Groups are (source, global step, seed) per task with split == "train" (`_src` names the run). A seen task's weight is scaled by its share of mixed
    groups (the ones GRPO learns from), at least `floor` so it can re-enter; a WebShop goal with a perfect
    purchase (reward >= 0.999) gets x`perfect` on top; an unseen task gets x`unseen`. Each env is then
    renormalised to its share, so the mix holds. Scaling starts from `base_weight` (the weight before the
    first reweight, stored on output), so repeated passes do not compound."""
    groups: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("split") == "train":
            groups[r["task"]][(r.get("_src"), r.get("min_global_steps"), r["seed"])].append(float(r.get("reward", 0) or 0))
    out = json.loads(json.dumps(manifest))
    for t in out["tasks"]:
        if t["status"] != "train":
            continue
        t["weight"] = t.setdefault("base_weight", t["weight"])
        gs = list(groups.get(t["task"], {}).values())
        if not gs:
            t["weight"], t["rollout_signal"] = t["weight"] * unseen, "unseen"
            continue
        mixed = sum(len(set(g)) > 1 for g in gs) / len(gs)
        best = t["env"] == "webshop" and any(r >= 0.999 for g in gs for r in g)
        t["weight"] = t["weight"] * max(floor, mixed) * (perfect if best else 1.0)
        t["rollout_signal"] = f"mixed {mixed:.2f}" + (" perfect" if best else "")
    for env, share in out["achieved_mix"].items():
        train = [t for t in out["tasks"] if t["env"] == env and t["status"] == "train"]
        total = sum(t["weight"] for t in train)
        for t in train if total else []:
            t["weight"] = round(share * t["weight"] / total, 6)
    return out
