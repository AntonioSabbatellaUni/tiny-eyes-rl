import json
import subprocess
import sys

from tiny_eyes.v2_mini_eval import summarize

MINIWOB = [
    '{"result": {"reward": 1.0}, "actions": [{"action": "click(\'1\')", "kind": "native_bid", "thinking_tokens": 10}]}',
    '{"result": {"reward": 0.0}, "actions": [{"action": "blah", "kind": "invalid", "thinking_tokens": 30},'
    ' {"action": "click(\'7\')", "kind": "native_bid", "rejected": true, "thinking_tokens": 0}]}',
]
WEBSHOP = [
    '{"reward": 1.0, "terminal_reason": "purchased", "decisions": [{"action": "fill(\'5\', \'x\')", "kind": "search",'
    ' "thinking_tokens": 20}, {"action": "click(\'9\')", "kind": "click", "thinking_tokens": 20},'
    ' {"action": "click(\'99\')", "kind": "invalid", "error": "no WebShop action for this BID", "thinking_tokens": 20}]}',
    '{"reward": 0.0, "terminal_reason": "max_decisions", "decisions": []}',
]


def test_summary_counts_shares_and_invalid_kinds():
    s = summarize([json.loads(x) for x in MINIWOB], [json.loads(x) for x in WEBSHOP], "step5")
    assert (s["miniwob_successes"], s["miniwob_episodes"]) == (1, 2)
    assert (s["webshop_purchases"], s["webshop_full"], s["webshop_mean_reward"]) == (1, 1, 0.5)
    # 6 actions: 2 clicks, 1 fill, 1 unparseable (no action), 2 rejected by the env
    assert (s["share_click"], s["share_fill"]) == (0.333, 0.167)
    assert (s["share_unparseable"], s["share_rejected"]) == (0.167, 0.333)
    assert s["mean_thinking_tokens"] == 16.7


def test_cli_handles_missing_and_empty_files(tmp_path):
    (tmp_path / "empty.jsonl").write_text("")
    out = subprocess.run([sys.executable, "-m", "tiny_eyes.v2_mini_eval", str(tmp_path / "missing.jsonl"),
                          str(tmp_path / "empty.jsonl")], capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": "src"}).stdout
    s = json.loads(out)
    assert (s["miniwob_episodes"], s["webshop_episodes"], s["share_click"], s["webshop_mean_reward"]) == (0, 0, None, None)
