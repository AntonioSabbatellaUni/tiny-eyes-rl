"""Create a static side-by-side batch from JSON episode descriptions."""
from __future__ import annotations

import argparse
import json
import os
import threading
import uuid
from pathlib import Path

from tiny_eyes.v2_demo.compare import comparison_path, export_html
from tiny_eyes.v2_demo.episode import EpisodeConfig, run_free_url
from tiny_eyes.v2_demo.server import DEFAULT_MODEL, DEFAULT_TRAJECTORY_DIR, ModelRegistry, parse_model_specs


def main(argv=None):
    from tiny_eyes.v2_demo.browser import find_chromium

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="JSON array of {mode, task/URL, goal, seed}")
    parser.add_argument("--model", action="append", default=None, help="NAME=PATH or NAME=http://... (repeat twice)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--trajectory-dir", default=DEFAULT_TRAJECTORY_DIR)
    parser.add_argument("--output", "--export-html", dest="output", default=None,
                        help="write the combined static HTML here (default: runs/v2-demo/compare/<timestamp>_<slug>.html)")
    parser.add_argument("--title", default="Tiny Eyes v2 comparison batch")
    parser.add_argument("--chromium-path", default=None)
    args = parser.parse_args(argv)
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        parser.error("--items must contain a nonempty JSON array")
    if any(item.get("mode") == "webshop" for item in items) and not os.environ.get("TINY_EYES_V2_ENV_URL"):
        parser.error("WebShop items require TINY_EYES_V2_ENV_URL")
    specs = parse_model_specs(args.model or [DEFAULT_MODEL])
    if len(specs) != 2:
        parser.error("batch comparison requires exactly two --model entries")
    models = ModelRegistry(specs, device=args.device)
    names = list(specs)
    comparisons = []
    for i, item in enumerate(items):
        mode = item.get("mode", "url")
        if mode not in ("miniwob", "url", "webshop"):
            parser.error(f"item {i}: mode must be miniwob, webshop, or url")
        task = (item.get("task", "") if mode == "miniwob" else
                f"webshop/goal{int(item['task_id'])}" if mode == "webshop" else "")
        url = item.get("url", "https://example.com") if mode == "url" else "https://example.com"
        goal = item.get("goal", "") if mode == "url" else ""
        seed = int(item.get("seed", 0))
        title = item.get("title") or item.get("task") or item.get("goal") or f"Episode {i+1}"
        comparison = {"title": title, "item": json.dumps(item, ensure_ascii=False), "agents": []}
        for agent_label, name in zip(("Original", "RL-trained"), names):
            if "generator" in locals(): generator = None
            models.release()
            generator = models.get(name)
            generator.greedy = True
            cfg = EpisodeConfig(url=url, goal=goal,
                                run_id=f"batch-{i}-{agent_label.lower()}-{uuid.uuid4().hex[:8]}",
                                model=name, max_steps=args.max_steps, seed=seed, task=task,
                                screenshot_policy="none" if mode == "webshop" else "initial+on_demand")
            events = []
            run_free_url(cfg, generator,
                         emit=lambda kind, **data: events.append({"kind": kind, **data}),
                         stop=threading.Event(), trajectory_root=args.trajectory_dir,
                         chromium_path=args.chromium_path or find_chromium())
            comparison["agents"].append({"name": agent_label, "events": events})
        comparisons.append(comparison)
    output = Path(args.output) if args.output else comparison_path(args.title)
    export_html(comparisons, output, args.title)
    print(output)


if __name__ == "__main__":
    main()
