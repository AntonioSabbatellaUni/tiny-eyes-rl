"""Teacher episodes to SFT rows: which steps are kept, and that no trace of dropped looks is left."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "freefall"))
from build_rows import DONE, DONE_THOUGHT, clean, episode, thought  # noqa: E402


def call(t, text, feedback="", confirmed="", **over):
    page = f"Task: x\nFeedback: {feedback}\nConfirmed commands so far: {confirmed}"
    content = [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": page}]
    request = {"messages": [{"role": "user", "content": content}]}
    return {"t": t, "status": 200, "finish": "stop", "text": text, "request": request, **over}


def test_only_steps_that_worked_are_kept():
    calls = [
        call(1, "inspect 1 2 3 4"),  # only looks
        call(2, "I will click now\nclick 5 5"),  # not only commands
        call(3, "click 5 5"),
        call(4, "press #9", confirmed="click 5 5 (ok)"),  # fails, see the next feedback
        call(5, 'type "Billing"\ninspect 1 2 3 4', "press #9 failed: gone", "click 5 5 (ok)"),
        call(6, "click 7 7", confirmed='click 5 5 (ok); type "Billing" (ok)', finish="length"),
        call(7, "click 5 5", confirmed="x"),
        call(
            8, "wait 1", confirmed="click 5 50 (ok); click 5 5 (error: stale)"
        ),  # another command, not the one before
        call(
            20, "inspect 1 2 3 4", confirmed='click 5 5 (ok); type "Billing" (ok)'
        ),  # shows the solved task
        call(21, "click 1 1"),
    ]
    good, why = episode(calls, solved=10)
    assert [(c["t"], lines) for c, lines in good] == [
        (3, ["click 5 5"]),
        (5, ['type "Billing"']),
        (20, [DONE]),
    ]
    assert why["command failed"] == why["call failed or cut"] == why["not a valid command"] == 1


def test_clean_removes_looks_from_the_history():
    text = 'Feedback: Use image 2 for screen\nConfirmed commands: click 5 5; inspect 1 2 3 4; type "a; b"'
    assert clean(text) == 'Confirmed commands: click 5 5; type "a; b"'


def test_thought_is_the_teachers_own_unless_it_is_wrong_or_missing():
    act, own = ["press #9"], "The list is open. Let me zoom in to check. I press Save."
    assert thought(call(1, "press #9", reasoning=own), act) == "The list is open. I press Save."
    assert thought(call(1, "press #9", reasoning="x " * 2000), act) is None
    # Still working on a finished task: the reasoning contradicts the answer we teach.
    assert thought(call(1, "press #9", reasoning=own), [DONE]) == DONE_THOUGHT
    after = 'Confirmed commands: press #9 on button "Save" (ok)'
    assert (
        thought(call(1, "press #9"), act, after)
        == 'The next step for this task is the button "Save".'
    )
    assert thought(call(1, "press #9"), ["press #8"], after) is None
    assert thought(call(1, "press #9", reasoning="The task is already done."), act) is None
    assert thought(call(1, 'done "x"', reasoning="It is saved."), [DONE]) == "It is saved."
