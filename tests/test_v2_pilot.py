"""Pilot configs, prompt variants, launcher dry-run, offer filter, budget and memory model.

No network, no GPU, no API key: the launcher dry-run is checked with stubbed curl/ssh/rsync.
"""
from __future__ import annotations

import os
import py_compile
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tiny_eyes.v2_policy import SYSTEM
from tiny_eyes.v2_prompt_variants import SYSTEM_AXTREE, SYSTEM_INITIAL, system_prompt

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
        assert cfg["max_new_tokens"] == "${oc.env:PILOT_MAX_NEW_TOKENS,128}"
        assert cfg["max_turns"] == "${oc.env:PILOT_MAX_TURNS,12}"
        assert cfg["enable_thinking"] == "${oc.env:PILOT_ENABLE_THINKING,false}"
    assert axtree["screenshot_policy"] == "none" and axtree["max_screenshots"] == 0
    # owner decision 24/11 evening: one initial screenshot, then on demand; 4 in total (SPEC §4.3)
    assert mm["screenshot_policy"] == "initial+on_demand" and mm["max_screenshots"] == 4


def test_pilot_settings_match_the_owner_spec():
    env = _env_file(ROOT / "configs/v2/pilot.env")
    assert env["PILOT_MODEL_REPO"] == "Qwen/Qwen3.5-0.8B"          # original, not -Base or step40
    assert env["PILOT_MODEL_REVISION"] == "2fc06364715b967f1860aea9cf38778875588b17"
    assert len(env["PILOT_MODEL_SHA256"]) == 64
    assert env["PILOT_PROMPTS_PER_UPDATE"] == "8" and env["PILOT_ROLLOUTS_PER_PROMPT"] == "8"
    assert env["PILOT_MINI_BATCH_PROMPTS"] == env["PILOT_PROMPTS_PER_UPDATE"]  # one step per update
    assert env["PILOT_ENABLE_THINKING"] == "true"
    assert env["PILOT_MAX_NEW_TOKENS"] == "512" and env["PILOT_ACTION_TOKENS"] == "48"
    assert env["PILOT_MAX_TURNS"] == "12"
    # veRL asserts that a packed micro-batch cap is >= the longest possible sequence
    longest = int(env["PILOT_MAX_PROMPT_LEN"]) + int(env["PILOT_MAX_RESPONSE_LEN"])
    assert longest <= int(env["PILOT_PPO_MAX_TOKEN_LEN_PER_GPU"])
    assert longest <= int(env["PILOT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU"])
    assert env["PILOT_INIT_MODEL"] == "Antonyo/tiny-eyes-v2-r12a-sft@step34"
    assert int(env["PILOT_MAX_PROMPT_LEN"]) >= 1210  # measured longest first prompt of the broader curriculum
    assert len(env["PILOT_INIT_MODEL_SHA256"]) == 64
    assert 10 <= int(env["PILOT_UPDATES"]) <= 20
    assert env["PILOT_SAVE_EVERY"] == "5" and env["PILOT_EVAL_EVERY"] == "10"
    # 24/11 the L40 OOMed at step 5 without offload (full-vocab entropy); entropy is now chunked and off, and the
    # 28/11 A/B on a 6000 Ada (64 traj, 12 turns) peaked at 32.6 GB without offload vs 28.0 GB with it
    assert env["PILOT_OPTIMIZER_OFFLOAD"] == "False"
    assert env["PILOT_MAX_HOURS"] and float(env["PILOT_MAX_HOURS"]) > 0


def test_axtree_prompt_never_advertises_the_screenshot_tool():
    assert "get_screenshot" not in SYSTEM_AXTREE
    assert "exactly ONE" in SYSTEM_AXTREE
    for form in ("click('BID')", "fill('BID', 'text')", "press('BID', 'Enter')", "done()"):
        assert form in SYSTEM_AXTREE
    assert system_prompt("none") == SYSTEM_AXTREE
    assert system_prompt("on_demand") == SYSTEM
    assert system_prompt("initial+on_demand") == SYSTEM_INITIAL
    assert "get_screenshot()" in SYSTEM  # the frozen prompt itself is unchanged


def test_initial_prompt_tells_the_policy_about_the_first_screenshot():
    assert "first message of each episode includes one real screenshot" in SYSTEM_INITIAL
    assert "get_screenshot()" in SYSTEM_INITIAL and "exactly ONE" in SYSTEM_INITIAL
    assert SYSTEM_INITIAL != SYSTEM != SYSTEM_AXTREE
    with pytest.raises(ValueError):
        system_prompt("always")


def test_run_grpo_pilot_prints_the_intended_overrides_for_both_variants():
    for variant, cfg in (("axtree", "agent_loop_v2_axtree.yaml"), ("mm", "agent_loop_v2_mm.yaml")):
        out = subprocess.run(
            ["bash", str(SCRIPTS / "run_grpo_pilot.sh"), variant, "t-run"],
            env={**os.environ, "PRINT_ONLY": "1", "REPO": str(ROOT), "NCPU": "16",
                 "PILOT_INIT_MODEL_DIR": "/workspace/models/v2pilot-init"},
            capture_output=True, text=True, check=True).stdout
        for needle in (cfg, "algorithm.adv_estimator=grpo", "data.train_batch_size=8",
                       "actor_rollout_ref.rollout.n=8", "trainer.total_training_steps=20",
                       "trainer.save_freq=5", "trainer.test_freq=10", "trainer.val_before_train=True",
                       "fsdp_config.optimizer_offload=False", "calculate_log_probs=True",
                       "use_kl_loss=True", "kl_loss_coef=0.01", "kl_loss_type=low_var_kl", "clip_grad=1.0",
                       "ref.log_prob_use_dynamic_bsz=true", "ref.log_prob_max_token_len_per_gpu=13312", "default_agent_loop=tiny_eyes_v2", "ray_init.num_cpus=13"):
            assert needle in out, needle
        assert "+data.apply_chat_template_kwargs.enable_thinking=true" in out
        assert "actor_rollout_ref.model.path=/workspace/models/v2pilot-init" in out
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
    for n in range(1, 13):
        assert f"== [{n}] " in out, n
    assert "dry-run complete" in out
    assert "PUT https://console.vast.ai/api/v0/instances/424242/" in out
    assert "HARD_STOP_HOURS=8" in out
    assert "enable_thinking=true" in out
    assert "thought_budget=512" in out and "init=Antonyo/tiny-eyes-v2-r12a-sft@step34" in out
    assert "sha256sum /workspace/models/v2pilot-init/model.safetensors" in out
    assert "TINY_EYES_V2_ENV_URL" in out and "never printed" in out
    assert "v1 template build" in out and "0.23.1rc" in out
    assert not calls.exists(), calls.read_text() if calls.exists() else ""  # no curl/ssh/rsync ran


def test_eval_webshop_only_skips_webarena_and_daytoday(tmp_path):
    home = tmp_path / "home"
    (home / ".config/vastai").mkdir(parents=True)
    (home / ".config/vastai/vast_api_key").write_text("FAKEKEY\n")
    env = {**os.environ, "HOME": str(home), "PILOT_EVAL_M5_SUITES": "webshop", "PILOT_EVAL_MINIWOB_SEEDS": "3"}
    proc = subprocess.run(["bash", str(ROOT / "scripts/v2/vast_pilot.sh"), "--dry-run", "--variant", "mm",
                           "--instance", "424242", "--run", "t-dry", "--stages", "eval", "--skip-setup"],
                          env=env, capture_output=True, text=True, cwd=ROOT)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert out.count("webshop_rollouts.py --model-url") == 2       # step10 and step20
    assert "webarena_rollouts.py --model-url" not in out and "daytoday_bench.py --model-url" not in out
    assert "--seeds 200000 200001 200002 " in out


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
    base = {"id": 1, "gpu_name": "RTX A6000", "gpu_ram": 49152, "gpu_frac": 1.0, "num_gpus": 1,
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
        _offer(id=7, reliability2=0.98), _offer(id=8, cpu_ram=59 * 1024),
        _offer(id=9, cpu_cores_effective=12.0), _offer(id=10, disk_space=50.0),
        _offer(id=12, gpu_name="CMP 170HX", gpu_ram=40 * 1024),
    ]
    cheaper = _offer(id=11, dph_total=0.30)
    kept = mod.select([good, *bad, cheaper])
    assert [o["id"] for o in kept] == [11, 1]  # cheapest first, nothing else
    query = mod.build_query("RTX 4090")
    assert query["gpu_name"] == {"eq": "RTX 4090"} and query["gpu_frac"] == {"eq": 1.0}
    assert query["reliability2"] == {"gte": 0.98} and query["cpu_ram"] == {"gte": 60 * 1024}
    assert "CMP 170HX" in mod.GPUS and query["gpu_ram"] == {"gte": 44 * 1024}


def test_pilot_budget_model_is_monotonic_and_labelled():
    import importlib.util

    spec = importlib.util.spec_from_file_location("vast_offers", SCRIPTS / "vast_offers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.pilot_hours(3.0) < mod.pilot_hours(4.0) < mod.pilot_hours(6.0)
    # slower upload makes the post-training tail longer
    assert mod.pilot_hours(4.0, inet_up_mbps=50) > mod.pilot_hours(4.0, inet_up_mbps=5000)
    row = mod.summarize(_offer(id=77, dph_total=0.5, inet_up=400))
    assert mod.gb_price(row) == "?/?"  # a missing price is not a free one
    assert mod.gb_price(mod.summarize(_offer(inet_down_cost=0.0, inet_up_cost=0.02))) == "0.000/0.020"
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


def _pull_stubs(tmp_path: Path, *, push_ok: bool) -> tuple[dict, Path]:
    """ssh and rsync stubs for pull_pilot.sh: one finished step (10), the HF push fails or works."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    calls = tmp_path / "calls.log"
    (stubs / "ssh").write_text(
        "#!/bin/sh\n"
        'for cmd in "$@"; do :; done\n'  # POSIX: the last argument is the remote command
        f'printf "%s\\n" "$cmd" >> "{calls}"\n'
        'case "$cmd" in\n'
        '  *latest_checkpointed_iteration*) echo 10 ;;\n'
        '  *"ls -d /workspace/ckpt"*) echo 10 ;;\n'
        f'  *"hf_checkpoint.py push"*) {"exit 0" if push_ok else "echo push-failed >&2; exit 1"} ;;\n'
        "esac\nexit 0\n")
    (stubs / "rsync").write_text(
        "#!/bin/sh\n"
        f'echo rsync "$@" >> "{calls}"\n'
        'dest=""; for a in "$@"; do dest=$a; done\n'
        'mkdir -p "$dest" && cd "$dest" && echo "{}" > config.json && '
        'shasum -a 256 config.json | sed "s# config.json# ./config.json#" > SHA256SUMS\n')
    for tool in (stubs / "ssh", stubs / "rsync"):
        tool.chmod(0o755)
    return {"PATH": f"{stubs}:{os.environ['PATH']}"}, calls


def _run_pull(tmp_path: Path, env_extra: dict, push_ok: bool):
    path_env, calls = _pull_stubs(tmp_path, push_ok=push_ok)
    dest = tmp_path / "weights"
    proc = subprocess.run(
        ["bash", str(SCRIPTS / "pull_pilot.sh"), "203.0.113.9", "2222", "t-pull", str(dest)],
        env={**os.environ, **path_env, **env_extra}, capture_output=True, text=True, check=False)
    return proc, dest, (calls.read_text() if calls.exists() else "")


@pytest.mark.skipif(shutil.which("shasum") is None, reason="needs shasum")
def test_pull_falls_back_to_rsync_when_the_hf_push_fails(tmp_path):
    proc, dest, calls = _run_pull(tmp_path, {"PILOT_CHECKPOINT_TRANSFER": "hf",
                                             "PILOT_HF_REPO": "me/tiny-eyes-v2-{run}"}, push_ok=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "HF transfer FAILED; falling back to rsync" in proc.stdout
    assert "hf_checkpoint.py push" in calls and "rsync" in calls      # HF tried first, then rsync
    assert (dest / "hf_t-pull_step10" / ".ok").exists()
    assert not (dest / "native_t-pull_step10").exists()                 # native stays on the box by default
    assert "--repo-id me/tiny-eyes-v2-t-pull" in calls                  # {run} substituted


def test_pull_with_rsync_transfer_never_touches_hf(tmp_path):
    proc, dest, calls = _run_pull(tmp_path, {"PILOT_CHECKPOINT_TRANSFER": "rsync"}, push_ok=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "hf_checkpoint.py" not in calls
    assert (dest / "hf_t-pull_step10" / ".ok").exists()


def test_box_sidecars_start_with_training_and_job_start_cannot_hang():
    wrapper = (ROOT / "scripts/v2/run_grpo_pilot_box.sh").read_text()
    assert 'box_sidecars.sh" start "${args[1]}"' in wrapper            # logs + export live with training
    side = (ROOT / "scripts/v2/box_sidecars.sh").read_text()
    for needle in ("gpu_util.csv", "pool_metrics.csv", "verl.model_merger", "hf_checkpoint.py\" push", ".pushed", "smoke-*"):
        assert needle in side, needle
    launcher = (ROOT / "scripts/v2/vast_pilot.sh").read_text()
    assert "ssh -n" in launcher and "setsid nohup" in launcher and "-lt 90" in launcher
    assert "gpulog.sh" not in launcher                                  # no launcher-side loggers any more


def test_divergence_guard_needs_two_consecutive_bad_steps():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_guard", SCRIPTS / "train_guard.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    ok = "step:12 - actor/entropy:np.float64(0.9) - actor/grad_norm:4.0\n"
    low_entropy = "step:13 - actor/entropy:np.float64(0.4) - actor/grad_norm:5.0\n"
    high_grad = "step:15 - actor/entropy:0.8 - actor/grad_norm:15.2\n"
    val = "step:14 - val-core/miniwob/reward/mean@1:0.4\n"  # no actor metrics: ignored
    assert not guard.diverged(guard.parse_steps(ok + low_entropy))
    assert guard.diverged(guard.parse_steps(ok + low_entropy + val + high_grad))
    assert guard.diverged(guard.parse_steps(high_grad + high_grad.replace("15:", "16:")))  # grad only
    nan = "step:16 - actor/entropy:0.8 - actor/grad_norm:np.float64(nan)\n"
    assert guard.diverged(guard.parse_steps(high_grad + nan))
    # r12-rl started at 0.32 and trained well at 0.25: only a drop below half of the first step stops a run
    low_start = "step:1 - actor/entropy:0.32 - actor/grad_norm:2.0\n"
    dips = "".join(f"step:{i} - actor/entropy:{{}} - actor/grad_norm:2.0\n" for i in (2, 3))
    assert not guard.diverged(guard.parse_steps(low_start + dips.format(0.25, 0.25)))
    assert guard.diverged(guard.parse_steps(low_start + dips.format(0.15, 0.15)))


def test_guard_counts_browser_failures_per_step():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_guard", SCRIPTS / "train_guard.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    assert guard.INFRA in (ROOT / "src/tiny_eyes/train/v2_agent_loop.py").read_text()
    assert guard.INFRA in (SCRIPTS / "vast_pilot.sh").read_text()
    step, fail = "step:{} - actor/entropy:0.3 - actor/grad_norm:2.0\n", guard.INFRA + "\n"
    assert guard.infra_failures(fail * 6 + step.format(1) + fail * 6 + step.format(2)) == 6
    assert guard.infra_failures(fail * 4 + "step:0 - val-core/x:0.4\n" + fail * 3 + step.format(1)) == 4
    assert guard.infra_failures(step.format(1) + fail * 7) == 7  # the unfinished step counts


def test_every_setting_the_agent_yaml_reads_is_exported():
    import re
    exported = " ".join(re.findall(r"^export (.*)", (SCRIPTS / "run_grpo_pilot.sh").read_text(), re.M))
    for name in ("mm", "axtree"):
        used = re.findall(r"oc\.env:(\w+)", (ROOT / f"configs/agent_loop_v2_{name}.yaml").read_text())
        assert used and all(re.search(rf"\b{key}\b", exported) for key in used), used
