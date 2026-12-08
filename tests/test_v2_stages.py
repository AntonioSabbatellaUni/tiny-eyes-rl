"""Staged GPU sequence: launcher dry-run (no calls), stage gating, cost refusal, vLLM / tunnel / guard
commands, suite task lists, eval purpose guards, and the vLLM token-count fallback. No network, no GPU.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tiny_eyes.v2_model_client import ModelClient

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/v2"


def _stubs(tmp_path: Path) -> tuple[dict, Path]:
    """curl/ssh/rsync/scp/nohup stubs that log instead of running: a dry run must call none of them."""
    home = tmp_path / "home"
    (home / ".config/vastai").mkdir(parents=True)
    (home / ".config/vastai/vast_api_key").write_text("FAKEKEY-do-not-print-123\n")
    (home / ".ssh").mkdir()
    (home / ".ssh/vast_ai_ed25519").write_text("fake")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    for tool in ("curl", "ssh", "rsync", "scp", "nohup", "caffeinate"):
        stub = bin_dir / tool
        stub.write_text(f'#!/bin/sh\necho {tool} "$@" >> "{calls}"\nexit 99\n')
        stub.chmod(0o755)
    env = {**os.environ, "HOME": str(home), "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "TINY_EYES_V2_ENV_TOKEN": "FAKETOKEN-do-not-print-456"}
    return env, calls


def _dry(tmp_path: Path, *args: str, extra_env: dict | None = None):
    env, calls = _stubs(tmp_path)
    env.update(extra_env or {})
    proc = subprocess.run(["bash", str(SCRIPTS / "vast_pilot.sh"), "--dry-run", "--variant", "mm",
                           "--instance", "424242", "--run", "t-stage", *args],
                          env=env, capture_output=True, text=True, cwd=ROOT)
    return proc, proc.stdout + proc.stderr, calls


def test_full_dry_run_lists_every_stage_in_order_and_calls_nothing(tmp_path):
    proc, out, calls = _dry(tmp_path)
    assert proc.returncode == 0, out
    assert "dry-run complete" in out
    assert "FAKEKEY" not in out and "FAKETOKEN" not in out
    assert not calls.exists(), calls.read_text() if calls.exists() else ""
    order = [out.index(marker) for marker in (
        "stage smoke:", "frozen eval [base]", "stage screen:", "stage pilot:",
        "frozen eval [step10]", "frozen eval [step20]", "result table:", "pause (stop, never destroy)")]
    assert order == sorted(order)
    assert "box_vllm.sh start /workspace/models/qwen3.5-0.8b-original base" in out
    assert "box_vllm.sh start /workspace/hf_t-stage_step10 step10" in out
    assert "--concurrency" in out  # M5-side suites are off by default during paid runs (PILOT_EVAL_M5_SUITES)
    assert "--purpose eval" in out and "--temperature 0" in out
    assert "--purpose screen" in out


def test_single_stage_runs_only_that_stage(tmp_path):
    proc, out, _ = _dry(tmp_path, "--stages", "eval")
    assert proc.returncode == 0, out
    assert "frozen eval [step10]" in out and "stage smoke:" not in out and "stage pilot:" not in out
    assert "stage screen:" not in out and "frozen eval [base]" not in out


def test_stage_order_is_canonical_whatever_order_is_typed(tmp_path):
    proc, out, _ = _dry(tmp_path, "--stages", "eval,smoke,baseline")
    assert proc.returncode == 0, out
    assert out.index("stage smoke:") < out.index("frozen eval [base]") < out.index("frozen eval [step10]")


def test_unknown_stage_is_refused(tmp_path):
    proc, out, _ = _dry(tmp_path, "--stages", "smoke,train")
    assert proc.returncode == 2 and "unknown stage: train" in out


def test_pilot_without_a_curriculum_says_so_in_dry_run(tmp_path):
    proc, out, _ = _dry(tmp_path, "--stages", "pilot")
    assert proc.returncode == 0, out
    assert "pilot needs the curriculum manifest" in out


def test_estimate_over_the_cap_is_reported_as_a_refusal(tmp_path):
    proc, out, _ = _dry(tmp_path, "--stages", "pilot,eval", extra_env={"PILOT_MAX_USD": "1"})
    assert proc.returncode == 0, out
    assert "WOULD REFUSE a real run" in out


def test_estimate_within_the_cap_says_a_real_run_proceeds(tmp_path):
    proc, out, _ = _dry(tmp_path, "--stages", "smoke", extra_env={"PILOT_MAX_USD": "4"})
    assert proc.returncode == 0, out
    assert "estimate within the caps" in out


def test_the_full_sequence_estimate_is_visible_against_the_owner_cap(tmp_path):
    proc, out, _ = _dry(tmp_path)
    line = [ln for ln in out.splitlines() if "cost estimate" in ln][0]
    # the proposed stage hours (configs/v2/pilot.env) at the reference price: printed, not hidden
    assert "~5.267 h" in line and "cap $4" in line


def test_the_dry_run_prints_the_watchdogs_the_tunnel_and_the_pause(tmp_path):
    proc, out, _ = _dry(tmp_path)
    assert "HARD_STOP_HOURS=8" in out and "PILOT_MAX_USD=4" in out
    assert "budget_guard.sh" in out and "tunnel_box.sh" in out
    assert "PUT https://console.vast.ai/api/v0/instances/424242/" in out


def test_vllm_serves_loopback_only_with_the_im_end_stop_id():
    out = subprocess.run(["bash", str(SCRIPTS / "box_vllm.sh"), "start", "/m/x", "base", "0.85"],
                         env={**os.environ, "PRINT_ONLY": "1", "EOS_IDS": "248044,248046"},
                         capture_output=True, text=True, check=True).stdout
    assert "--host 127.0.0.1" in out and "--served-model-name base" in out
    assert "248044" in out and "248046" in out  # <|endoftext|> and <|im_end|> (the turn terminator)
    assert "0.0.0.0" not in out


def test_vllm_stop_and_status_are_safe_without_a_started_server(tmp_path):
    env = {**os.environ, "STATE": str(tmp_path / "state")}
    stop = subprocess.run(["bash", str(SCRIPTS / "box_vllm.sh"), "stop"], env=env, capture_output=True, text=True)
    assert stop.returncode == 0 and "no vLLM started by this script" in stop.stdout
    status = subprocess.run(["bash", str(SCRIPTS / "box_vllm.sh"), "status"], env=env, capture_output=True, text=True)
    assert "not running" in status.stdout


def test_tunnel_forwards_only_the_two_fixed_ports_over_one_ssh_and_binds_loopback():
    out = subprocess.run(["bash", str(SCRIPTS / "tunnel_box.sh"), "up", "203.0.113.9", "2222"],
                         env={**os.environ, "PRINT_ONLY": "1"}, capture_output=True, text=True, check=True).stdout
    ssh_line = [ln for ln in out.splitlines() if ln.startswith("ssh -f -N")][0]
    assert "-R 127.0.0.1:19201:127.0.0.1:19201" in ssh_line    # box env pool <- M5 <- 2019 Mac
    assert "-L 127.0.0.1:18000:127.0.0.1:18010" in ssh_line     # M5 <- box vLLM
    assert ssh_line.count("-R ") == 1 and ssh_line.count("-L ") == 1
    assert "0.0.0.0" not in out and "GatewayPorts" not in out


def test_tunnel_env_host_box_has_no_mac_forward():
    out = subprocess.run(["bash", str(SCRIPTS / "tunnel_box.sh"), "up", "203.0.113.9", "2222"],
                         env={**os.environ, "PRINT_ONLY": "1", "ENV_HOST": "box"},
                         capture_output=True, text=True, check=True).stdout
    assert "mac2019" not in out and "-R " not in out and "0.0.0.0" not in out
    assert "-L 127.0.0.1:18000:127.0.0.1:18010" in out and "-L 127.0.0.1:3311:127.0.0.1:3301" in out


def test_dry_run_env_host_box_starts_the_pool_on_the_box(tmp_path):
    proc, out, calls = _dry(tmp_path, extra_env={"PILOT_ENV_HOST": "box"})
    assert proc.returncode == 0, out
    assert "setup_box_webshop_venv.sh" in out and "box_env_services.sh start" in out
    assert "ENV_HOST=box" in out and "tunnel_mac2019" not in out
    assert "FAKETOKEN" not in out and not calls.exists()


def test_budget_guard_stops_on_hours_spend_and_continues_otherwise():
    guard = SCRIPTS.parent / "vast" / "budget_guard.sh"
    base = {**os.environ, "BUDGET_GUARD_TEST": "1", "PILOT_MAX_USD": "4", "HARD_STOP_HOURS": "8"}

    def run(seconds_ago: int, dph: str) -> str:
        env = {**base, "BUDGET_TEST_DPH": dph, "BUDGET_START_EPOCH": str(int(__import__("time").time()) - seconds_ago)}
        return subprocess.run(["bash", str(guard), "1"], env=env, capture_output=True, text=True, check=True).stdout

    assert "hours 9.00 >= 8" in run(9 * 3600, "0.49")        # hour cap
    assert "spend 4.00 >= 4" in run(2 * 3600, "2.00")        # dollar cap at 2 $/h after 2 h
    assert "0.49 USD 1.00 h" in run(3600, "0.49")            # keeps going
    assert "STOP 1 (test: no API call)" in run(9 * 3600, "0.49")  # a stop never reaches the API in test mode


def test_budget_guard_with_unknown_price_still_enforces_hours():
    guard = SCRIPTS.parent / "vast" / "budget_guard.sh"
    env = {**os.environ, "BUDGET_GUARD_TEST": "1", "PILOT_MAX_USD": "4", "HARD_STOP_HOURS": "8",
           "BUDGET_TEST_DPH": "0", "BUDGET_START_EPOCH": str(int(__import__("time").time()) - 9 * 3600)}
    out = subprocess.run(["bash", str(guard), "1"], env=env, capture_output=True, text=True, check=True).stdout
    assert "hours 9.00 >= 8" in out


def test_suite_lists_come_from_the_manifests():
    def ids(*args: str) -> list[str]:
        out = subprocess.run(["python3", str(SCRIPTS / "suite_args.py"), *args],
                             capture_output=True, text=True, check=True).stdout.strip()
        return out.split(",")

    assert len(ids("miniwob-test")) == 13 and all(t.startswith("browsergym/miniwob.") for t in ids("miniwob-test"))
    assert len(set(ids("miniwob-screen"))) == 45  # click-scroll-list excluded: unnamed options
    assert ids("webshop-test") == [str(i) for i in range(13)]     # human goals, held out, never trained
    webshop = ids("webshop-train")
    assert len(set(webshop)) == 52
    assert set(webshop).isdisjoint(ids("webshop-test"))
    assert ids("webshop-train", "4") == webshop[:4]
    assert len(ids("webarena-eval")) == 40
    assert len(ids("webarena-eval", "104")) == 104
    assert all(not t.startswith("browsergym/miniwob.click-tab") for t in ids("miniwob-screen"))


def test_screen_refuses_test_families_and_eval_refuses_training_families(tmp_path):
    base = [sys_python(), str(SCRIPTS / "miniwob_screen.py")]
    screen = subprocess.run([*base, "--purpose", "screen", "--model-url", "http://127.0.0.1:1/v1",
                             "--tasks", "browsergym/miniwob.click-tab"],
                            capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": "src"})
    assert screen.returncode == 2 and "reserved" in screen.stderr
    evaluation = subprocess.run([*base, "--purpose", "eval", "--model-url", "http://127.0.0.1:1/v1",
                                 "--tasks", "browsergym/miniwob.click-button"],
                                capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": "src"})
    assert evaluation.returncode == 2 and "test split only" in evaluation.stderr


def sys_python() -> str:
    import sys
    return sys.executable


def test_vllm_usage_fills_generated_tokens_for_one_choice(monkeypatch):
    fake = {"choices": [{"index": 0, "message": {"content": "click('12')"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 377, "completion_tokens": 7}}
    client = ModelClient("http://127.0.0.1:18000/v1", model="base")
    monkeypatch.setattr(client, "_request", lambda *a, **k: fake)
    result = client.chat([{"role": "user", "content": "hi"}], temperature=0.0)
    assert result.choices[0].generated_tokens == 7 and result.prompt_tokens == 377
    fake["choices"].append({"index": 1, "message": {"content": "x"}, "finish_reason": "stop"})
    assert client.chat([{"role": "user", "content": "hi"}], n=2).choices[0].generated_tokens == 0  # not guessed


def test_curriculum_manifest_cli_round_trip(tmp_path):
    rows = [{"task": "browsergym/miniwob.click-a", "seed": 42, "result": {"reward": 1.0 if i < 3 else 0.0}}
            for i in range(8)]
    miniwob = tmp_path / "miniwob.jsonl"
    miniwob.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "cur.json"
    proc = subprocess.run(["python3", str(SCRIPTS / "curriculum_manifest.py"), "--run", "t",
                           "--miniwob", str(miniwob), "--candidates", str(tmp_path / "none.json"),
                           "--out", str(out), "--report", str(tmp_path / "cur.md"),
                           "--mix", "miniwob=0.5,webshop=0.35,webarena=0.15", "--created", "2026-11-24"],
                          capture_output=True, text=True, cwd=ROOT,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads(out.read_text())
    assert manifest["achieved_mix"]["miniwob"] == 1.0           # WebShop not trainable: reallocated
    assert manifest["reallocated_from"] == {"webshop": 0.35, "webarena": 0.15}
    assert (tmp_path / "cur.md").read_text().startswith("# Curriculum screen")


def test_pilot_env_declares_the_stage_budget_and_mixture_settings():
    values = {}
    for line in (ROOT / "configs/v2/pilot.env").read_text().splitlines():
        line = line.split("  #")[0].strip()
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    assert values["PILOT_STAGES"] == "smoke,baseline,screen,pilot,eval"
    assert float(values["PILOT_MAX_USD"]) == 4 and float(values["PILOT_MAX_HOURS"]) == 8
    assert float(values["PILOT_MIX_MINIWOB"]) + float(values["PILOT_MIX_WEBSHOP"]) + \
        float(values["PILOT_MIX_WEBARENA"]) == pytest.approx(1.0)
    assert values["PILOT_EVAL_SEED_BASE"] == "200000"           # frozen eval seeds: disjoint from val (100000+)
    assert values["PILOT_VARIANT"] == "mm"


def test_launcher_python_entrypoints_load_without_running_work():
    scripts = set()
    for shell in ("vast_pilot.sh", "pull_pilot.sh", "run_grpo_pilot_box.sh", "box_sidecars.sh"):
        scripts.update(re.findall(r"scripts/v2/([a-z_]+\.py)", (SCRIPTS / shell).read_text()))

    code = """
import runpy
import sys
from pathlib import Path

for script in sys.argv[1:]:
    sys.path.insert(0, str(Path(script).parent))
    if Path(script).name == "pool_metrics_log.py":
        # This script parses arguments at module level.
        sys.argv = [script, "--help"]
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as exc:
            assert exc.code == 0, script
    else:
        runpy.run_path(script)
    sys.path.pop(0)
"""
    subprocess.run([sys.executable, "-c", code, *[str(SCRIPTS / s) for s in sorted(scripts)]],
                   cwd=ROOT, env={**os.environ, "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"},
                   capture_output=True, text=True, check=True, timeout=30)


def test_offload_ab_dry_run_adds_a_second_smoke_without_optimizer_offload(tmp_path):
    proc, out, _ = _dry(tmp_path, extra_env={"PILOT_SMOKE_AB_OFFLOAD": "1"})
    assert proc.returncode == 0, out
    assert "smoke-nooffload-t-stage --disable-optimizer-offload --token-budget-validated" in out
    # pilot.env turns offload off: the real training job gets the two flags the box script requires
    assert "run_grpo_pilot_box.sh mm t-stage --disable-optimizer-offload --token-budget-validated" in out


def test_budget_guard_retries_a_rejected_stop_until_vast_reports_stopped(tmp_path):
    guard = SCRIPTS.parent / "vast" / "budget_guard.sh"
    home = tmp_path / "home"
    (home / ".config/vastai").mkdir(parents=True)
    (home / ".config/vastai/vast_api_key").write_text("FAKEKEY-do-not-print\n")
    stubs = tmp_path / "bin"
    stubs.mkdir()
    puts = tmp_path / "puts"
    # curl stub: 1st PUT rejected, later PUTs accepted; listing says running until a PUT was accepted
    (stubs / "curl").write_text(f'''#!/bin/sh
n=$(cat "{puts}" 2>/dev/null || echo 0)
case " $* " in
  *" PUT "*) n=$((n + 1)); echo $n > "{puts}"
     [ $n -ge 2 ] && echo '{{"success": true}}' || echo '{{"success": false, "msg": "nope"}}' ;;
  *) [ $n -ge 2 ] && st=stopped || st=running
     echo '{{"instances": [{{"id": 7, "actual_status": "'$st'", "dph_total": 1.0}}]}}' ;;
esac
''')
    (stubs / "curl").chmod(0o755)
    env = {**os.environ, "HOME": str(home), "PATH": f"{stubs}:{os.environ['PATH']}", "STOP_EVERY": "0", "STOP_SETTLE": "0",
           "PILOT_MAX_USD": "4", "HARD_STOP_HOURS": "8",
           "BUDGET_START_EPOCH": str(int(__import__("time").time()) - 9 * 3600)}
    out = subprocess.run(["bash", str(guard), "7"], env=env, capture_output=True, text=True,
                         check=True, timeout=30).stdout
    assert "not confirmed" in out and out.rstrip().endswith("7 stopped"), out
    assert puts.read_text().strip() == "2"
    assert "FAKEKEY" not in out


def test_budget_guard_stops_exactly_at_the_cap():
    guard = SCRIPTS.parent / "vast" / "budget_guard.sh"
    env = {**os.environ, "BUDGET_GUARD_TEST": "1", "PILOT_MAX_USD": "1", "HARD_STOP_HOURS": "8",
           "BUDGET_TEST_DPH": "1", "BUDGET_START_EPOCH": str(int(__import__("time").time()) - 3600)}
    out = subprocess.run(["bash", str(guard), "1"], env=env, capture_output=True, text=True, check=True).stdout
    assert "spend 1.00 >= 1" in out


def test_launcher_cap_check_uses_the_unrounded_estimate():
    # $0.502 rounds to 0.50 for display, but must still fail a $0.50 cap
    text = (SCRIPTS / "vast_pilot.sh").read_text()
    check = next(line for line in text.splitlines() if "exceeds PILOT_MAX_USD" in line)
    assert "h * r > c" in check and "EST_USD" not in check.split("&& die")[0]
    rc = subprocess.run(["awk", "-v", "h=1.004", "-v", "r=0.5", "-v", "c=0.50", "BEGIN{exit !(h * r > c)}"]).returncode
    assert rc == 0


def _vast_stub(tmp_path, listings):
    """curl stub: every PUT accepted; listing reads return `listings` in order (last one repeats).
    Each entry is a status, '' (empty reply), 'garbage' (not JSON) or 'missing' (not in the list)."""
    home = tmp_path / "home"
    (home / ".config/vastai").mkdir(parents=True)
    (home / ".config/vastai/vast_api_key").write_text("FAKEKEY-do-not-print\n")
    seq = tmp_path / "listings"
    seq.write_text("\n".join(listings) + "\n")
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "curl").write_text(f'''#!/bin/sh
case " $* " in *" PUT "*) echo '{{"success": true}}'; exit 0 ;; esac
st=$(head -1 "{seq}"); [ $(wc -l < "{seq}") -gt 1 ] && sed -i.bak 1d "{seq}"
case "$st" in
  "") ;; garbage) echo '<html>502</html>' ;;
  missing) echo '{{"instances": []}}' ;;
  *) echo '{{"instances": [{{"id": 7, "actual_status": "'$st'", "dph_total": 1.0, "public_ipaddr": "x"}}]}}' ;;
esac
''')
    (stubs / "curl").chmod(0o755)
    return {**os.environ, "HOME": str(home), "PATH": f"{stubs}:{os.environ['PATH']}",
            "STOP_EVERY": "0", "STOP_SETTLE": "0"}


def test_budget_guard_never_takes_a_failed_read_for_a_stop(tmp_path):
    # after the stop: empty reply, HTML error, still running, then stopped -> exits only at "stopped"
    env = {**_vast_stub(tmp_path, ["running", "", "garbage", "running", "stopped"]),
           "PILOT_MAX_USD": "4", "HARD_STOP_HOURS": "8",
           "BUDGET_START_EPOCH": str(int(__import__("time").time()) - 9 * 3600)}
    out = subprocess.run(["bash", str(SCRIPTS.parent / "vast" / "budget_guard.sh"), "7"], env=env,
                         capture_output=True, text=True, check=True, timeout=30).stdout
    assert out.count("not confirmed") == 3 and out.rstrip().endswith("7 stopped"), out


def test_budget_guard_keeps_guarding_a_loading_instance():
    env = {**os.environ, "BUDGET_GUARD_TEST": "1", "BUDGET_TEST_STATUS": "loading", "PILOT_MAX_USD": "4",
           "HARD_STOP_HOURS": "8", "BUDGET_START_EPOCH": str(int(__import__("time").time()))}
    out = subprocess.run(["bash", str(SCRIPTS.parent / "vast" / "budget_guard.sh"), "1"], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert "exits" not in out and "0.00 USD" in out, out  # still guarding, spend counted


def test_idle_watchdog_hard_stop_waits_for_a_real_stop_and_missing_three_times(tmp_path):
    env = {**_vast_stub(tmp_path, ["running", "garbage", "missing", "missing", "running", "missing",
                                   "missing", "missing"]), "HARD_STOP_HOURS": "0", "EVERY": "0"}
    out = subprocess.run(["bash", str(SCRIPTS.parent / "vast" / "idle_watchdog.sh"), "7"], env=env,
                         capture_output=True, text=True, check=True, timeout=30).stdout
    # garbage, missing, missing, running (resets), missing, missing, missing (3rd in a row) -> stopped
    assert out.count("not confirmed") == 6 and out.rstrip().endswith("7 stopped"), out
    assert "FAKEKEY" not in out
