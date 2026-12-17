"""Run one free-URL episode from the shell and print its summary (no HTTP server).

    python -m tiny_eyes.v2_demo.cli --url https://example.com --goal "open the More information link" \
        --model qwen3.5-0.8b=runs/v2-smoke/hf --run-id example-1
"""
import argparse
import json
import threading

from tiny_eyes.v2_demo.episode import EpisodeConfig, run_free_url
from tiny_eyes.v2_demo.server import DEFAULT_TRAJECTORY_DIR, ModelRegistry, parse_model_specs


def main(argv=None):
    from tiny_eyes.v2_demo.browser import find_chromium

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default="qwen3.5-0.8b=runs/v2-smoke/hf")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--trajectory-dir", default=DEFAULT_TRAJECTORY_DIR)
    parser.add_argument("--chromium-path", default=None)
    args = parser.parse_args(argv)
    specs = parse_model_specs([args.model])
    name = next(iter(specs))
    cfg = EpisodeConfig(url=args.url, goal=args.goal, run_id=args.run_id, model=name,
                        max_steps=args.max_steps, max_new_tokens=args.max_new_tokens,
                        seed=args.seed, stop_on_noop_repeat=True)
    models = ModelRegistry(specs, device=args.device)

    def emit(kind, **data):
        if kind in ("decision", "outcome", "error", "screenshot"):
            printable = {k: v for k, v in data.items() if k != "image"}
            print(json.dumps({"kind": kind, **printable}, ensure_ascii=False), flush=True)

    summary = run_free_url(cfg, models.get(name), emit=emit, stop=threading.Event(),
                           trajectory_root=args.trajectory_dir,
                           chromium_path=args.chromium_path or find_chromium())
    print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
