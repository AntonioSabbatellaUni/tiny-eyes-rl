from tiny_eyes.policy import extract_action, extract_actions
from tiny_eyes.prompt import HELD_OUT, chat_prompt, sample_variant, system_prompt


def test_extract_action():
    assert extract_action("I will click(2) now") == "click(2)"
    assert extract_action('fill(3, "a (b) c")') == 'fill(3, "a (b) c")'
    assert extract_action('Action: click_text(1, "odio")') == 'click_text(1, "odio")'
    assert extract_action("zoom(80, 130, 200)") == "zoom(80, 130, 200)"
    assert extract_action("no idea") is None
    assert extract_action("click(") is None


def test_variants_differ_and_eval_is_held_out():
    assert len({system_prompt(v) for v in range(4)}) == 4
    assert all(sample_variant(s, eval_mode=True)[0] == HELD_OUT for s in range(20))
    assert HELD_OUT not in {sample_variant(s, eval_mode=False)[0] for s in range(50)}


def test_shuffle_keeps_done_last_and_is_deterministic():
    a = chat_prompt("g", "[1] x", [], variant=1, fmt=1, seed=7)
    assert a == chat_prompt("g", "[1] x", [], variant=1, fmt=1, seed=7)
    assert a.index("done()") > a.index("zoom(")
    assert a.endswith("<|im_start|>assistant\n<think>\n")


def test_extract_multiple_actions():
    assert extract_actions('fill(3, "Myron"); click(1)') == ['fill(3, "Myron")', "click(1)"]
    assert extract_actions("click(1); click(2); click(3); click(4)") == ["click(1)", "click(2)", "click(3)"]
    assert extract_actions('fill(1, "a; click(9)"); done()') == ['fill(1, "a; click(9)")', "done()"]
    assert extract_actions("nothing") == []
