"""Classify WebArena-Verified tasks that touch the wikipedia site.

Reads runs/v2-wa/source/tasks.json and writes the `native` block of
manifests/v2_wikipedia_tasks.json. A native task is runnable here only if every
site it lists is served by this environment (wikipedia alone). Tasks that also
need map or gitlab are kept, with their reason, so the owner can see them.

Run with the isolated interpreter (no cwd imports):
    python3 -I scripts/v2/wiki_native_tasks.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "runs" / "v2-wa" / "source" / "tasks.json"
OUT = ROOT / "manifests" / "v2_wikipedia_tasks.json"
SERVED_HERE = {"wikipedia"}


def classify() -> dict:
    tasks = json.loads(SRC.read_text())
    native: list[dict] = []
    for t in tasks:
        sites = list(t.get("sites", []))
        if "wikipedia" not in sites:
            continue
        missing = sorted(set(sites) - SERVED_HERE)
        native.append(
            {
                "task_id": t["task_id"],
                "sites": sites,
                "intent": t["intent"],
                "evaluators": [e["evaluator"] for e in t.get("eval", [])],
                "runnable_here": not missing,
                "blocked_by_sites": missing,
                "reason": (
                    "runnable: wikipedia-only"
                    if not missing
                    else f"needs {', '.join(missing)} site (not served here)"
                ),
            }
        )
    return {
        "source": "runs/v2-wa/source/tasks.json (WebArena-Verified 1.2.3)",
        "total_wikipedia_referencing": len(native),
        "runnable_here": sum(1 for n in native if n["runnable_here"]),
        "tasks": native,
    }


def main() -> None:
    block = classify()
    doc = json.loads(OUT.read_text()) if OUT.exists() else {}
    doc["native"] = block
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(f"native: {block['total_wikipedia_referencing']} referencing, "
          f"{block['runnable_here']} runnable here -> {OUT}")


if __name__ == "__main__":
    main()
