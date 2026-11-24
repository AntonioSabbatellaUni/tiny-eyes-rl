"""Prepare WebShop's official 1k-product dataset and verify native scoring/isolation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/opt/webshop")
OUT = Path("/data/results/webshop-small")
SMALL_DATA = {
    "items_shuffle_1000.json": "1EgHdxQ_YxqIQlvvq5iKlCrkEKR6-j0Ib",
    "items_ins_v2_1000.json": "1IduG0xl544V_A_jv3tHXC0kyFi7PnyBu",
    "items_human_ins.json": "14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O",
}
SOURCE_REV = "64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare() -> dict:
    import gdown

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, file_id in SMALL_DATA.items():
        path = data_dir / name
        if not path.is_file():
            downloaded = gdown.download(id=file_id, output=str(path), quiet=False)
            if not downloaded or not path.is_file():
                raise RuntimeError(f"Official WebShop Small download failed: {name}")

    required = [data_dir / name for name in SMALL_DATA]
    # Recreate only the 1k index used by the upstream small default; skip the 100/100k indexes.
    index = ROOT / "search_engine" / "indexes_1k"
    if index.exists() and any(index.iterdir()) and not (index / "segments_1").exists():
        raise RuntimeError(f"Incomplete Lucene index at {index}; move it aside and rerun prepare")
    if not (index / "segments_1").exists():
        search_dir = ROOT / "search_engine"
        for name in ("resources_100", "resources", "resources_1k", "resources_100k"):
            (search_dir / name).mkdir(exist_ok=True)
        subprocess.run([sys.executable, "convert_product_file_format.py"], cwd=search_dir, check=True)
        subprocess.run([
            sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection",
            "--input", "resources_1k", "--index", "indexes_1k",
            "--generator", "DefaultLuceneDocumentGenerator", "--threads", "1",
            "--storePositions", "--storeDocvectors", "--storeRaw",
        ], cwd=search_dir, check=True)

    return {
        "webshop_commit": SOURCE_REV,
        "dataset_sources": {
            name: {"sha256": sha256(path), "bytes": path.stat().st_size}
            for name, path in zip(SMALL_DATA, required)
        },
        "index_directory": str(index),
        "index_ready": index.is_dir() and any(index.iterdir()),
    }


def _goal_key(goal: dict) -> str:
    content = {
        "asin": goal["asin"],
        "instruction": goal["instruction_text"],
        "attributes": sorted(goal["attributes"]),
        "options": goal["goal_options"],
    }
    encoded = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _split(asin: str) -> str:
    bucket = int(hashlib.sha256(("tiny-eyes-webshop-small-v1:" + asin).encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def _native_envs(group_size: int):
    from web_agent_site.envs.web_agent_text_env import SimServer, WebAgentTextEnv

    random.seed(233)
    anchor = WebAgentTextEnv(observation_mode="text", human_goals=True, num_products=1000)
    server: SimServer = anchor.server
    envs = [anchor]
    for i in range(1, group_size):
        envs.append(WebAgentTextEnv(
            observation_mode="text", human_goals=True, num_products=1000,
            server=server, session_prefix=f"tey-worker-{i}-",
        ))
    return server, envs


def scorer_fixtures(server, goals: list[dict]) -> dict:
    from web_agent_site.engine.goal import get_reward, get_type_reward

    products = server.product_item_dict
    rows = []
    for goal in goals:
        target = products[goal["asin"]]
        target_price = server.product_prices[goal["asin"]]
        full, full_info = get_reward(target, goal, target_price, goal["goal_options"], verbose=True)
        bad_product = next((
            product for asin, product in products.items()
            if asin != goal["asin"] and get_type_reward(product, goal)["r_type"] == 0.0
        ), None)
        if bad_product is None:
            continue
        fail, _ = get_reward(bad_product, goal, server.product_prices[bad_product["asin"]], {}, verbose=True)
        # Same correct product and options, but a known price constraint violation.
        over_price = goal["price_upper"] + 1.0
        partial, _ = get_reward(target, goal, over_price, goal["goal_options"], verbose=True)
        if abs(float(full) - 1.0) < 1e-9 and abs(float(fail)) < 1e-9 and 0.0 < float(partial) < 1.0:
            rows.append({
                "task_key": _goal_key(goal),
                "asin": goal["asin"],
                "native_reward": {"success": float(full), "partial": float(partial), "failure": float(fail)},
                "partial_cause": "same exact product/options but price set above native goal upper bound",
                "success_components": full_info,
            })
            if len(rows) == 3:
                break
    return {
        "kind": "native_scorer_calibration_only",
        "policy_evaluation": False,
        "definition": "WebShop get_reward; success is score 1.0; partial is (0,1); failure is 0.0.",
        "fixtures": rows,
    }


def manifest() -> dict:
    if not (ROOT / "data/items_shuffle_1000.json").exists():
        raise RuntimeError("Dataset missing: run prepare first")
    server, envs = _native_envs(1)
    try:
        goals = server.goals
        rows = []
        for index, goal in enumerate(goals):
            rows.append({
                "task_key": _goal_key(goal),
                "native_index": index,
                "group_id": "asin:" + goal["asin"],
                "split": _split(goal["asin"]),
                "goal": goal["instruction_text"],
                "asin": goal["asin"],
                "goal_options": goal["goal_options"],
            })
        rows.sort(key=lambda row: row["task_key"])
        counts = {name: sum(row["split"] == name for row in rows)
                  for name in ("train", "validation", "test")}
        return {
            "schema_version": 1,
            "source": "princeton-nlp/WebShop",
            "source_revision": SOURCE_REV,
            "dataset_variant": "official setup.sh -d small (1000 products), human goal subset",
            "group_key": "ASIN/product; all instructions for one product stay in one split",
            "split_rule": "sha256('tiny-eyes-webshop-small-v1:' + ASIN) mod 100; 80/10/10",
            "counts": counts,
            "tasks": rows,
            "native_reward_calibration": scorer_fixtures(server, goals),
        }
    finally:
        for env in envs:
            env.close()


def group8() -> dict:
    server, envs = _native_envs(8)
    try:
        entries = []
        chosen_asins = set()
        for i, goal in enumerate(server.goals):
            if _split(goal["asin"]) != "train" or goal["asin"] in chosen_asins:
                continue
            chosen_asins.add(goal["asin"])
            entries.append((i, goal))
            if len(entries) == 8:
                break
        if len(entries) != 8:
            raise RuntimeError("Fewer than eight distinct train-product goals are available")

        def reset_and_search(i: int):
            native_idx, expected = entries[i]
            env = envs[i]
            env.reset(session=native_idx)
            observed_goal = env.get_instruction_text()
            if observed_goal != expected["instruction_text"]:
                raise AssertionError(f"Worker {i} got a different goal")
            # Independent, non-destructive page transition within this native task session.
            env.step(f"search[{expected['query']}]")
            if env.get_instruction_text() != observed_goal:
                raise AssertionError(f"Worker {i} goal changed after its own search")
            return {
                "worker": i,
                "native_index": native_idx,
                "session": env.session,
                "asin": expected["asin"],
                "goal": observed_goal,
                "search_complete": True,
            }

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(reset_and_search, range(8)))
        session_ids = [item["session"] for item in results]
        assert len(set(session_ids)) == 8
        assert all(item["session"] in server.user_sessions for item in results)
        return {
            "requested_workers": 8,
            "completed_workers": len(results),
            "parallel": True,
            "distinct_asins": len({item["asin"] for item in results}),
            "distinct_sessions": len(set(session_ids)),
            "state_isolation": "PASS: concurrent search kept each worker's native goal/session separate",
            "workers": results,
        }
    finally:
        for env in envs:
            env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "manifest", "group8"))
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        result = prepare()
        result["pinned_runtime"] = {
            "python": "3.8.20", "gym": "0.24.0", "pyserini": "0.17.0",
            "spacy": "3.3.0", "spacy_model": "en_core_web_sm 3.3.0",
            "torch": "1.11.0", "lucene_index": "upstream 1k product index",
        }
        (OUT / "prepare.json").write_text(json.dumps(result, indent=2) + "\n")
    elif args.mode == "manifest":
        result = manifest()
        path = OUT / "splits.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        result = {"manifest": str(path), "counts": result["counts"],
                  "calibration_fixtures": len(result["native_reward_calibration"]["fixtures"])}
    else:
        result = group8()
        (OUT / "group8.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
