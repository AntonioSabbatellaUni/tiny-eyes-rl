"""System prompts for the screenshot policies, derived from the frozen v2 prompt.

The frozen `SYSTEM` (PROMPT_VERSION browsergym-bid-v2) is unchanged. Each variant replaces only
the sentence about screenshots, so the model is never told about a tool or an image the run does
not provide:

* `none`              (AXTree-only): the get_screenshot() sentence is removed.
* `on_demand`         the frozen prompt, unchanged.
* `initial+on_demand` the sentence also says that the first message of each episode carries one
                      screenshot (owner decision 24/11 evening, SPEC_V2 §4.3).
"""
from __future__ import annotations

from tiny_eyes.v2_policy import SYSTEM, TOOLS_MODE, tools_wording

_SCREENSHOT_SENTENCE = (
    "You may request a real screenshot by replying exactly get_screenshot() when visual inspection\n"
    "would help. Otherwise reply with exactly ONE native BrowserGym BID action and nothing else:"
)
_AXTREE_SENTENCE = "Reply with exactly ONE native BrowserGym BID action and nothing else:"
_INITIAL_SENTENCE = (
    "The first message of each episode includes one real screenshot of the page. You may request\n"
    "another by replying exactly get_screenshot() when visual inspection would help. Otherwise reply\n"
    "with exactly ONE native BrowserGym BID action and nothing else:"
)

if TOOLS_MODE:  # SYSTEM already has the tools wording; the sentences must match it
    _SCREENSHOT_SENTENCE, _AXTREE_SENTENCE, _INITIAL_SENTENCE = map(
        tools_wording, (_SCREENSHOT_SENTENCE, _AXTREE_SENTENCE, _INITIAL_SENTENCE))
SYSTEM_AXTREE = SYSTEM.replace(_SCREENSHOT_SENTENCE, _AXTREE_SENTENCE)
SYSTEM_INITIAL = SYSTEM.replace(_SCREENSHOT_SENTENCE, _INITIAL_SENTENCE)
# the frozen prompt changed: fail loudly instead of leaking or dropping the tool
if SYSTEM_AXTREE == SYSTEM or SYSTEM_INITIAL == SYSTEM:
    raise RuntimeError("frozen v2 prompt no longer contains the screenshot sentence; update variant")


def system_prompt(policy: str) -> str:
    """Prompt for a resolved screenshot policy: none | on_demand | initial+on_demand."""
    if policy == "none":
        return SYSTEM_AXTREE
    if policy == "initial+on_demand":
        return SYSTEM_INITIAL
    if policy == "on_demand":
        return SYSTEM
    raise ValueError(f"unknown screenshot policy: {policy}")
