import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "gpu_stage_memory", Path(__file__).parents[1] / "scripts/v2/gpu_stage_memory.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_stage_peak_uses_only_samples_after_begin(tmp_path):
    MODULE.CSV = tmp_path / "gpu_util.csv"
    MODULE.STAGES = tmp_path / "stages"
    MODULE.CSV.write_text("2026/11/24 10:00:00, 1 %, 2 %, 100 MiB, 45000 MiB, 10 W\n")
    MODULE.main("begin", "pilot")
    with MODULE.CSV.open("a") as f:
        f.write("2026/11/24 10:00:05, 90 %, 80 %, 35000 MiB, 45000 MiB, 200 W\n")
        f.write("2026/11/24 10:00:10, 85 %, 75 %, 34000 MiB, 45000 MiB, 190 W\n")
    MODULE.main("end", "pilot")
    result = json.loads((tmp_path / "stages/pilot.json").read_text())
    assert result["gpu_samples"] == 2
    assert result["peak_memory_used_mib"] == 35000
    assert result["peak_gpu_util_pct"] == 90
