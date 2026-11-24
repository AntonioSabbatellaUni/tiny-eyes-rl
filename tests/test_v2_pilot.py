"""Pilot configs, prompt variants, launcher dry-run, offer filter, budget and memory model.

No network, no GPU, no API key: the launcher dry-run is checked with stubbed curl/ssh/rsync.
"""
from __future__ import annotations

import os
import py_compile
import subprocess
from pathlib import Path

import pytest
import yaml

from tiny_eyes.v2_policy import SYSTEM
from tiny_eyes.v2_prompt_variants import SYSTEM_AXTREE, system_prompt

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/v2"


def _env_file(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        line = line.split("  #")[0].split(" #")[0].strip()
        if line and "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


def test_agent_loop_variants_declare_the_intended_screenshot_contract():
    axtree = yaml.safe_load((ROOT / "configs/agent_loop_v2_axtree.yaml").read_text())[0]
    mm = yaml.safe_load((ROOT / "configs/agent_loop_v2_mm.yaml").read_text())[0]
    for cfg in (axtree, mm):
        assert cfg["name"] == "tiny_eyes_v2"
        assert cfg["_target_"] == "tiny_eyes.train.v2_agent_loop.TinyEyesV2AgentLoop"
        assert cfg["max_new_tokens"] == 128 and cfg["max_turns"] == 12
    assert axtree["screenshot_policy"] == "off" and axtree["max_screenshots"] == 0
    assert mm["screenshot_policy"] == "optional" and mm["max_screenshots"] == 4  # SPEC §4.3


def test_pilot_settings_match_the_owner_spec():
    env = _env_file(ROOT / "configs/v2/pilot.env")
    assert env["PILOT_MODEL_REPO"] == "Qwen/Qwen3.5-0.8B"          # original, not -Base or step40
    assert env["PILOT_MODEL_REVISION"] == "2fc06364715b967f1860aea9cf38778875588b17"
    assert len(env["PILOT_MODEL_SHA256"]) == 64
    assert env["PILOT_PROMPTS_PER_UPDATE"] == "4" and env["PILOT_ROLLOUTS_PER_PROMPT"] == "8"
    assert env["PILOT_MINI_BATCH_PROMPTS"] == env["PILOT_PROMPTS_PER_UPDATE"]  # one step per update
    assert 10 <= int(env["PILOT_UPDATES"]) <= 20
    assert env["PILOT_SAVE_EVERY"] == "10" and env["PILOT_EVAL_EVERY"] == "10"
    assert env["PILOT_OPTIMIZER_OFFLOAD"] == "True"                 # v1 OOM lesson
    assert env["PILOT_MAX_HOURS"] and float(env["PILOT_MAX_HOURS"]) > 0


def test_axtree_prompt_never_advertises_the_screenshot_tool():
    assert "get_screenshot" not in SYSTEM_AXTREE
    assert "exactly ONE" in SYSTEM_AXTREE
    for form in ("click('BID')", "fill('BID', 'text')", "press('BID', 'Enter')", "done()"):
        assert form in SYSTEM_AXTREE
    assert system_prompt(False) == SYSTEM_AXTREE
    assert system_prompt(True) == SYSTEM
    assert "get_screenshot()" in SYSTEM  # the frozen prompt itself is unchanged


def test_run_grpo_pilot_prints_the_intended_overrides_for_both_variants():
    for variant, cfg in (("axtree", "agent_loop_v2_axtree.yaml"), ("mm", "agent_loop_v2_mm.yaml")):
        out = subprocess.run(
            ["bash", str(SCRIPTS / "run_grpo_pilot.sh"), variant, "t-run"],
            env={**os.environ, "PRINT_ONLY": "1", "REPO": str(ROOT), "NCPU": "16"},
            capture_output=True, text=True, check=True).stdout
        for needle in (cfg, "algorithm.adv_estimator=grpo", "data.train_batch_size=4",
                       "actor_rollout_ref.rollout.n=8", "trainer.total_training_steps=20",
                       "trainer.save_freq=10", "trainer.test_freq=10", "trainer.val_before_train=True",
                       "fsdp_config.optimizer_offload=True", "calculate_log_probs=True",
                       "use_kl_loss=False", "default_agent_loop=tiny_eyes_v2", "ray_init.num_cpus=13"):
            assert needle in out, needle
        assert "enable_thinking=False" in out
        other = "agent_loop_v2_mm.yaml" if variant == "axtree" else "agent_loop_v2_axtree.yaml"
        assert other not in out


def test_pilot_overrides_reach_the_command_for_smoke_runs():
    out = subprocess.run(
        ["bash", str(SCRIPTS / "run_grpo_pilot.sh"), "mm", "smoke"],
        env={**os.environ, "PRINT_ONLY": "1", "REPO": str(ROOT), "NCPU": "16", "PILOT_UPDATES": "1",
             "PILOT_SAVE_EVERY": "1"},
        capture_output=True, text=True, check=True).stdout
    assert "trainer.total_training_steps=1" in out and "trainer.save_freq=1" in out


def test_run_grpo_pilot_refuses_unknown_variant():
    proc = subprocess.run(["bash", str(SCRIPTS / "run_grpo_pilot.sh"), "video", "x"],
                          env={**os.environ, "PRINT_ONLY": "1", "REPO": str(ROOT)},
                          capture_output=True, text=True)
    assert proc.returncode == 2 and "unknown variant" in proc.stderr


def test_launcher_dry_run_prints_every_step_and_touches_nothing(tmp_path):
    home = tmp_path / "home"
    (home / ".config/vastai").mkdir(parents=True)
    (home / ".config/vastai/vast_api_key").write_text("FAKEKEY-do-not-print-123\n")
    (home / ".ssh").mkdir()
    (home / ".ssh/vast_ai_ed25519").write_text("fake")
    stubs = tmp_path / "bin"
    stubs.mkdir()
    calls = tmp_path / "calls.log"
    for tool in ("curl", "ssh", "rsync", "scp", "nohup"):
        stub = stubs / tool
        stub.write_text(f'#!/bin/sh\necho {tool} "$@" >> "{calls}"\nexit 99\n')
        stub.chmod(0o755)
    env = {**os.environ, "HOME": str(home), "PATH": f"{stubs}:{os.environ['PATH']}",
           "TINY_EYES_V2_ENV_TOKEN": "FAKETOKEN-do-not-print-456"}
    proc = subprocess.run(["bash", str(ROOT / "scripts/v2/vast_pilot.sh"), "--dry-run", "--variant", "mm",
                           "--instance", "424242", "--run", "t-dry", "--env-url", "http://10.0.0.5:8080"],
                          env=env, capture_output=True, text=True, cwd=ROOT)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "FAKEKEY" not in out                                 # the key is never printed
    assert "FAKETOKEN" not in out                               # neither is the env-pool token
    for n in range(1, 12):
        assert f"== [{n}] " in out, n
    assert "dry-run complete" in out
    assert "PUT https://console.vast.ai/api/v0/instances/424242/" in out
    assert "HARD_STOP_HOURS=8" in out
    assert "values never printed): TINY_EYES_V2_ENV_PYTHON TINY_EYES_V2_ENV_URL TINY_EYES_V2_ENV_TOKEN" in out
    assert "starts with 0.32" in out
    assert not calls.exists(), calls.read_text() if calls.exists() else ""  # no curl/ssh/rsync ran


def test_launcher_refuses_bad_arguments():
    cases = (["--variant", "mm"],                                  # no instance id: never guess one
             ["--dry-run", "--instance", "1", "--variant", "video"],
             ["--dry-run", "--instance", "1"])                     # variant is required
    for args in cases:
        proc = subprocess.run(["bash", str(ROOT / "scripts/v2/vast_pilot.sh"), *args],
                              capture_output=True, text=True)
        assert proc.returncode == 2, (args, proc.stderr)


def test_shell_scripts_parse_and_watchdog_has_the_budget_guard():
    for script in ("scripts/v2/vast_pilot.sh", "scripts/v2/pull_pilot.sh",
                   "scripts/v2/run_grpo_pilot.sh", "scripts/vast/idle_watchdog.sh"):
        subprocess.run(["bash", "-n", str(ROOT / script)], check=True)
    watchdog = (ROOT / "scripts/vast/idle_watchdog.sh").read_text()
    assert "HARD_STOP_HOURS" in watchdog and "KEEP_ALIVE" in watchdog


def test_python_entrypoints_compile():
    for script in ("scripts/v2/vast_offers.py", "scripts/v2/memory_estimate.py",
                   "scripts/v2/check_hf_export.py"):
        py_compile.compile(str(ROOT / script), doraise=True)


def _offer(**overrides):
    base = {"id": 1, "gpu_name": "RTX 3090", "gpu_ram": 24576, "gpu_frac": 1.0, "num_gpus": 1,
            "rentable": True, "rented": False, "verification": "verified", "reliability2": 0.995,
            "cpu_ram": 131072, "cpu_cores_effective": 32.0, "disk_space": 500.0, "dph_total": 0.45,
            "inet_up": 500.0, "inet_down": 500.0, "driver_version": "595", "cuda_max_good": 13.2,
            "geolocation": "X"}
    base.update(overrides)
    return base


def test_offer_filter_keeps_only_full_reliable_big_offers():
    import importlib.util

    spec = importlib.util.spec_from_file_location("vast_offers", SCRIPTS / "vast_offers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    good = _offer(id=1)
    bad = [
        _offer(id=2, gpu_frac=0.5), _offer(id=3, num_gpus=2), _offer(id=4, rented=True),
        _offer(id=5, rentable=False), _offer(id=6, verification="unverified"),
        _offer(id=7, reliability2=0.98), _offer(id=8, cpu_ram=60 * 1024),
        _offer(id=9, cpu_cores_effective=12.0), _offer(id=10, disk_space=50.0),
    ]
    cheaper = _offer(id=11, dph_total=0.30)
    kept = mod.select([good, *bad, cheaper])
    assert [o["id"] for o in kept] == [11, 1]  # cheapest first, nothing else
    query = mod.build_query("RTX 4090")
    assert query["gpu_name"] == {"eq": "RTX 4090"} and query["gpu_frac"] == {"eq": 1.0}
    assert query["reliability2"] == {"gte": 0.98} and query["cpu_ram"] == {"gte": 64 * 1024}


def test_pilot_budget_model_is_monotonic_and_labelled():
    import importlib.util

    spec = importlib.util.spec_from_file_location("vast_offers", SCRIPTS / "vast_offers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.pilot_hours(3.0) < mod.pilot_hours(4.0) < mod.pilot_hours(6.0)
    # slower upload makes the post-training tail longer
    assert mod.pilot_hours(4.0, inet_up_mbps=50) > mod.pilot_hours(4.0, inet_up_mbps=5000)
    row = mod.summarize(_offer(id=77, dph_total=0.5, inet_up=400))
    assert row["usd_base"] == pytest.approx(row["hours_base"] * 0.5, abs=0.01)
    assert row["usd_low"] < row["usd_base"] < row["usd_high"]


def test_memory_model_matches_the_known_failure_modes():
    import importlib.util

    spec = importlib.util.spec_from_file_location("memory_estimate", SCRIPTS / "memory_estimate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    peak = mod.trainer_peak_gb
    assert peak(8192, True, True) < peak(16384, True, True) < peak(32768, True, True)
    assert peak(16384, True, True) < peak(16384, False, True)        # offload saves Adam on GPU
    assert peak(16384, True, True) < peak(16384, True, False)        # chunked logits save VRAM
    # full-vocab logits over a 32k sequence cannot fit either card: chunking is mandatory there
    assert peak(32768, True, False) > 48 * mod.HEADROOM
    # the v1 OOM case: on-GPU optimizer with full logits does not fit 24 GB
    assert peak(8192, False, False) > 24 * mod.HEADROOM
    assert mod.kv_tokens_available(48) > mod.kv_tokens_available(24) > 0
    assert any("ESTIMATE" in line for line in mod.table())
