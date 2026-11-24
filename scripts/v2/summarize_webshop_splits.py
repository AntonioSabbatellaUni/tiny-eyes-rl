"""Owner metrics per WebShop split: purchase rate, mean reward, reward==1 rate, groups with variance,
and action validity. Input: results/v2/webshop_<split>.jsonl (one row per episode).

Usage: python scripts/v2/summarize_webshop_splits.py results/v2/webshop_train.jsonl [...]
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tiny_eyes.v2_rollouts import is_mixed  # noqa: E402


def summarize(path: Path) -> dict:
    eps = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rewards = [e["reward"] for e in eps]
    dec = [d for e in eps for d in e["decisions"]]
    kinds = Counter(d.get("kind") for d in dec)
    groups = defaultdict(list)
    for e in eps:
        groups[e["task_id"]].append(e["reward"])
    mixed = sum(is_mixed(r) for r in groups.values())
    return {
        "split": eps[0]["split"] if eps else path.stem,
        "episodes": len(eps),
        "goals": len(groups),
        "purchase_rate": sum(e["terminal_reason"] == "purchased" for e in eps) / len(eps),
        "mean_reward": statistics.mean(rewards),
        "reward_eq_1_rate": sum(r >= 1.0 for r in rewards) / len(rewards),
        "reward_gt_0_rate": sum(r > 0 for r in rewards) / len(rewards),
        "groups_with_variance": f"{mixed}/{len(groups)}",
        "action_validity": 1 - kinds.get("invalid", 0) / len(dec),
        "decisions": len(dec),
        "decision_kinds": dict(kinds),
        "invalid_per_episode": statistics.mean(e["invalid"] for e in eps),
        "terminal": dict(Counter(e["terminal_reason"] for e in eps)),
        "mean_decisions": statistics.mean(len(e["decisions"]) for e in eps),
    }


def main() -> None:
    for arg in sys.argv[1:]:
        s = summarize(Path(arg))
        print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
