"""Screening episodes -> curriculum sampling manifest for the GRPO pilot (library: tiny_eyes.v2_curriculum).

  python scripts/v2/curriculum_manifest.py --run RUN \
      --miniwob results/v2/RUN/screen/miniwob.jsonl \
      [--webshop results/v2/RUN/screen/webshop.jsonl] \
      [--webarena results/v2/RUN/screen/webarena.jsonl --webarena-root results/v2/RUN/screen/webarena_eval] \
      --candidates manifests/v2_miniwob_tasks.proposed.json \
      --out manifests/v2_curriculum_RUN.json --report results/v2/RUN/screen/curriculum.md

Or reweight an existing manifest from training rollouts (weight scaled by the share of mixed groups):
  python scripts/v2/curriculum_manifest.py --run RUN --reweight OLD.json --trajectories EP.jsonl ... --out NEW.json

Writes the manifest (read by scripts/v2/make_dataset.py --curriculum) and a markdown report. Missing
inputs are allowed: their environment is reported as unscreened, never assumed to be trainable.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tiny_eyes import v2_curriculum as cur  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--miniwob")
    ap.add_argument("--webshop")
    ap.add_argument("--webarena")
    ap.add_argument("--webarena-root", help="dir of s<sample>/<task>/eval_result.json (native scores)")
    ap.add_argument("--candidates", default=str(ROOT / "manifests/v2_miniwob_tasks.proposed.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    ap.add_argument("--created", default=dt.date.today().isoformat())
    ap.add_argument("--min-mixed", type=int, default=1)
    ap.add_argument("--max-success", type=float, default=1.0, help="drop tasks with screen success >= X")
    ap.add_argument("--mix", default="", help="target mixture, e.g. miniwob=0.5,webshop=0.35,webarena=0.15")
    ap.add_argument("--reweight", help="existing manifest to reweight from --trajectories (skips screening)")
    ap.add_argument("--trajectories", nargs="*", default=[], help="training trajectory jsonl files")
    args = ap.parse_args(argv)
    if args.reweight:
        base = json.loads(Path(args.reweight).read_text())
        rows = [{**r, "_src": str(Path(f).parent)} for f in args.trajectories for r in cur.load_episodes(Path(f))]
        if not rows:
            raise SystemExit("--reweight needs non-empty --trajectories")
        manifest = cur.reweight(base, rows)
        manifest.update(name=f"v2_curriculum_{args.run}", run=args.run, created=args.created,
                        reweighted_from=base["name"])
        Path(args.out).write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"wrote {args.out}: {len(rows)} rollouts")
        return 0

    episodes: dict[str, list[dict]] = {}
    if args.miniwob:
        episodes["miniwob"] = cur.load_episodes(Path(args.miniwob))
    if args.webshop:
        episodes["webshop"] = cur.load_episodes(Path(args.webshop))
    scores = None
    if args.webarena:
        episodes["webarena"] = cur.load_episodes(Path(args.webarena))
        scores = cur.load_webarena_scores(Path(args.webarena_root or Path(args.webarena).parent))
    candidates = {}
    if Path(args.candidates).exists():
        candidates["miniwob"] = cur.miniwob_candidates(json.loads(Path(args.candidates).read_text()))
    screened = cur.screen(episodes, scores)
    target = dict(cur.TARGET_MIX)
    if args.mix:
        target = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
        if set(target) != set(cur.ENVS):
            raise SystemExit(f"--mix must name exactly {', '.join(cur.ENVS)}")
    manifest = cur.build_manifest(screened, run=args.run, created=args.created,
                                  candidates=candidates, target=target, min_mixed=args.min_mixed,
                                  max_success=args.max_success)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(cur.render_markdown(manifest))
    print(f"wrote {out}: achieved {manifest['achieved_mix']}; summary {manifest['summary']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
