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

from tiny_eyes.v2_policy import OBSERVATION_TOOLS, SYSTEM, TOOLS, TOOLS_MODE, tools_wording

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


_OBSERVATION_TEXT = ("\nTwo observation tools do not change the page and are replied alone: "
                     "read_element('BID') returns element text; read_element('BID', offset, limit) "
                     "returns a later part; find_text('query') returns matching snippets with BIDs. "
                     "Use them when the tree says content was omitted.")
_OBSERVATION_TOOLS_TEXT = ("\nTwo observation tools do not change the page and are called alone: "
                           "read_element returns element text (offset and limit return a later part); "
                           "find_text returns matching snippets with BIDs. "
                           "Use them when the tree says content was omitted.")
_WEBSHOP_TOOLS = ("click", "fill", "done")


def tool_contract(env_type: str, policy: str) -> tuple[str, list[dict]]:
    """(system prompt, ordered tool schemas) for one env, shared by training and eval.

    Text mode returns the training prompt unchanged and no tools. Tools mode: WebShop offers
    click, fill, done, read_element, find_text; other envs every action tool, read_element, find_text, and get_screenshot + click_xy
    only when the screenshot policy offers it.
    """
    prompt = system_prompt("none" if env_type == "webshop" else policy)
    if TOOLS_MODE:
        # the pool compresses both envs' trees, so both get the observation tools
        if env_type == "webshop":
            return prompt + _OBSERVATION_TOOLS_TEXT, [
                t for t in TOOLS if t["function"]["name"] in _WEBSHOP_TOOLS] + OBSERVATION_TOOLS
        visual = {"get_screenshot", "click_xy"}  # click_xy needs a screenshot to read coordinates from
        tools = [t for t in TOOLS if t["function"]["name"] not in visual] + OBSERVATION_TOOLS
        return prompt + _OBSERVATION_TOOLS_TEXT, tools + [t for t in TOOLS if policy != "none"
                                                          and t["function"]["name"] in visual]
    prompt += _OBSERVATION_TEXT
    if env_type == "webshop":
        prompt = prompt.replace("native BrowserGym BID action", "native BID action")
        start = prompt.index("Allowed action forms:")
        end = prompt.index("Never combine actions.", start) + len("Never combine actions.")
        prompt = (prompt[:start] + "Allowed action forms: click('BID'), fill('BID', 'text'). "
                  "Never combine actions." + prompt[end:])
    return prompt, []
