import json

from tiny_eyes.v2_mini_eval import summarize

MINIWOB = [
    '{"task": "a", "result": {"reward": 1.0}, "actions": [{"action": "click(\'1\')", "kind": "native_bid", "thinking_tokens": 10}]}',
    '{"task": "b", "result": {"reward": 0.0}, "actions": [{"action": "blah", "kind": "invalid", "thinking_tokens": 30}]}',
]
WEBSHOP = [
    '{"reward": 1.0, "terminal_reason": "purchased", "decisions": [{"action": "fill(\'5\', \'x\')", "kind": "search", "thinking_tokens": 20}, {"action": "click(\'9\')", "kind": "click", "thinking_tokens": 20}]}',
    '{"reward": 0.0, "terminal_reason": "max_decisions", "decisions": []}',
]


def test_summary_counts_and_shares():
    s = summarize([json.loads(x) for x in MINIWOB], [json.loads(x) for x in WEBSHOP], "step5")
    assert (s["miniwob_successes"], s["miniwob_episodes"]) == (1, 2)
    assert (s["webshop_purchases"], s["webshop_full"], s["webshop_mean_reward"]) == (1, 1, 0.5)
    assert (s["share_click"], s["share_fill"], s["share_unparseable"]) == (0.5, 0.25, 0.25)
    assert s["mean_thinking_tokens"] == 20.0
