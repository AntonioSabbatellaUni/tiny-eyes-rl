"""Prompt for the policy: system rules + goal + current observation + short history."""

SYSTEM = """You control a web browser to complete a task. You cannot see the screen directly.
A vision model lists what it sees as numbered elements with their centre in pixels:
  [3] "Submit" (text) @ (102, 154)      text it read
  [5] <text box> (text box) @ (90, 110)  object without text
Labels can be wrong (a button may be called "text box"). Text lines are whole lines.

Reply with exactly ONE action:
  click(ID)                click the centre of element ID
  click_text(ID, "word")   click a word inside the text line of element ID
  click_xy(X, Y)           click pixel coordinates
  fill(ID, "text")         click a field, clear it and type the text
  type("text")             type into the focused field
  press("Enter")           press a key
  scroll("down")           scroll down (or "up")
  zoom(X, Y, PERCENT)      look closer at the area around (X, Y), PERCENT 150-400;
                           use it when what you need is not in the list
  done()                   the task is complete"""


def user_message(goal: str, obs_text: str, history: list[str]) -> str:
    past = "\n".join(f"- {a}" for a in history[-5:]) or "- (none)"
    return f"Task: {goal}\n\nPrevious actions:\n{past}\n\nElements now visible:\n{obs_text}\n\nNext action?"


def chat_prompt(goal: str, obs_text: str, history: list[str]) -> str:
    """Raw Qwen chat template, opened inside <think> (for budget forcing via /completions)."""
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user_message(goal, obs_text, history)}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n")
