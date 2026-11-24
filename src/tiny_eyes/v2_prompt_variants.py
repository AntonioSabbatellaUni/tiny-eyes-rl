"""System prompt for the two pilot variants, derived from the frozen v2 prompt.

The frozen `SYSTEM` (PROMPT_VERSION browsergym-bid-v2) is unchanged. The AXTree-only variant
removes only the sentence that advertises `get_screenshot()`, so the model is never told a
tool exists that the run does not provide. Everything else is identical.
"""
from __future__ import annotations

from tiny_eyes.v2_policy import SYSTEM

_SCREENSHOT_SENTENCE = (
    "You may request a real screenshot by replying exactly get_screenshot() when visual inspection\n"
    "would help. Otherwise reply with exactly ONE native BrowserGym BID action and nothing else:"
)
_AXTREE_SENTENCE = "Reply with exactly ONE native BrowserGym BID action and nothing else:"

SYSTEM_AXTREE = SYSTEM.replace(_SCREENSHOT_SENTENCE, _AXTREE_SENTENCE)
if SYSTEM_AXTREE == SYSTEM:  # the frozen prompt changed: fail loudly instead of leaking the tool
    raise RuntimeError("frozen v2 prompt no longer contains the screenshot sentence; update variant")


def system_prompt(screenshots: bool) -> str:
    return SYSTEM if screenshots else SYSTEM_AXTREE
