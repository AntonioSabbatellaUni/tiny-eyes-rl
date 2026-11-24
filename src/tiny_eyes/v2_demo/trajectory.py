"""Auto-saved trajectories: one JSONL file per run plus PNGs for requested screenshots only."""
from __future__ import annotations

import json
import time
from pathlib import Path


class TrajectoryWriter:
    def __init__(self, root: str | Path, run_id: str):
        self.dir = Path(root) / run_id
        self.screenshots = self.dir / "screenshots"
        self.screenshots.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "trajectory.jsonl"

    def write(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": round(time.time(), 3), **record},
                                    ensure_ascii=False) + "\n")

    def save_png(self, step: int, png: bytes) -> str:
        """Store a requested screenshot; returns its path relative to the run directory."""
        name = f"step-{step:03d}.png"
        (self.screenshots / name).write_bytes(png)
        return f"screenshots/{name}"
