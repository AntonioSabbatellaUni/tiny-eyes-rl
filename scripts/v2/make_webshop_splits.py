"""Build manifests/v2_webshop_tasks.json from the synthetic goal dump (results/v2/webshop_synth_goals.json).

train        200 synthetic goals, random sample (seed 20261124)
validation   100 held-out synthetic goals (not train, not generalization); ASINs may repeat train
generalization 100 synthetic goals whose ASIN AND attribute combination never appear in train
test         the 13 human goals (indices 0-12 on the human-goal server, tey-webshop-server)
"""
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261124
N_TRAIN, N_VAL, N_GEN = 200, 100, 100

goals = json.loads((ROOT / "results/v2/webshop_synth_goals.json").read_text())
_h = (ROOT / "results/v2/webshop_human_goals.json").read_text()
human = json.loads(_h[_h.find("["):])
human_asins = {h["asin"] for h in human}  # the 13 test products: never in train or validation
rnd = random.Random(SEED)
pool = [i for i in range(len(goals)) if goals[i]["asin"] not in human_asins]
train = set(rnd.sample(pool, N_TRAIN))
train_asins = {goals[i]["asin"] for i in train}
train_combos = {frozenset(goals[i]["attributes"]) for i in train}
novel = [i for i in range(len(goals)) if i not in train
         and goals[i]["asin"] not in human_asins and goals[i]["asin"] not in train_asins
         and frozenset(goals[i]["attributes"]) not in train_combos]
gen = sorted(rnd.sample(novel, N_GEN))
gen_set = set(gen)
rest = [i for i in range(len(goals)) if i not in train and i not in gen_set
        and goals[i]["asin"] not in human_asins]
val = sorted(rnd.sample(rest, N_VAL))

def entry(i, split, reason):
    g = goals[i]
    return {"task_id": i, "split": split, "asin": g["asin"], "attributes": g["attributes"],
            "instruction": g["instruction_text"], "reason": reason}

manifest = {
    "name": "v2_webshop_tasks",
    "env": "tiny-eyes-webshop-synth (Mac 2019, container tey-webshop-synth, 127.0.0.1:3301): upstream WebShop@64fa2a5 with get_goals/load_products human_goals=False",
    "server_tests": {
        "goal_count": len(goals),
        "served_indices": "0-6909 (HTTP 200); 6910+ HTTP 500",
        "determinism": "instruction text identical across container restart for 11 probe indices (results/v2/webshop_synth_fingerprint_run1.json vs run2)",
        "scripted_good_vs_bad_5_goals": "good>bad 3/5 (ties on 0 and 3); rewards in [0,1]; results/v2/webshop_synth_good_bad.jsonl",
    },
    "seed": SEED,
    "counts": {"train": len(train), "validation": len(val), "generalization_test": len(gen),
               "test_human": 13},
    "rules": {
        "train": "random sample of synthetic goals",
        "validation": "held-out synthetic goals; ASINs and attribute combinations may repeat train",
        "generalization_test": "synthetic goals whose ASIN and attribute combination both never appear in train",
        "test": "13 human-goal indices on tey-webshop-server (eval only, never trained on)",
    },
    "human_test_asins_excluded_from_train_and_validation": sorted(human_asins),
    "synthetic_goals_sharing_a_human_test_asin": sum(g["asin"] in human_asins for g in goals),
    "distinct_asins_train": len(train_asins),
    "distinct_combos_train": len(train_combos),
    "novel_pool_size": len(novel),
    "train": [entry(i, "train", "random synthetic goal") for i in sorted(train)],
    "validation": [entry(i, "validation", "held-out synthetic goal") for i in val],
    "generalization_test": [entry(i, "generalization_test", "ASIN and attribute combo unseen in train") for i in gen],
    "test": [{"task_id": i, "split": "test", "server": "tey-webshop-server:3300 (human goals)",
              "reason": "human-goal set, eval only"} for i in range(13)],
}
# sanity: disjoint splits, generalization really unseen
assert not (train & set(val)) and not (train & gen_set) and not (set(val) & gen_set)
assert all(goals[i]["asin"] not in train_asins for i in gen)
assert not (train_asins & human_asins) and not (set(goals[i]["asin"] for i in val) & human_asins)
assert all(goals[i]["asin"] not in human_asins for i in gen)
assert all(frozenset(goals[i]["attributes"]) not in train_combos for i in gen)
(ROOT / "manifests/v2_webshop_tasks.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
print(manifest["counts"], "novel pool", len(novel), "train asins", len(train_asins))
