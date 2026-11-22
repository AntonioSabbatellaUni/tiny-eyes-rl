"""Policy prompts, with paraphrased variants so the policy learns the task, not one wording.

System variants 0-2 are for training/data generation; variant 3 is HELD OUT for evaluation.
"""
import random

_ACTIONS = [
    ("click(ID)", "click element ID (ID is the number in brackets, e.g. click(3))"),
    ('click_text(ID, "word")', "click one word inside the text line of element ID"),
    ("click_xy(X, Y)", "click at pixel X, Y (only if the element is not in the list)"),
    ('fill(ID, "text")', "click field ID and type the text, in one step (use this for any input)"),
    ('type("text")', "type into the field that is already selected"),
    ('press("Enter")', "press a key"),
    ('scroll("down")', 'scroll the page, "down" or "up"'),
    ("zoom(X, Y, PERCENT)", "see the area around X, Y enlarged (PERCENT 150-400) when the element you need is missing"),
    ("done()", "the task is finished"),
]

_RULES = """Rules:
- ID is always the NUMBER in brackets, never the text: click(3), not click("Submit").
- To write in a field use fill(ID, "text"); then click the button. You can do both in one reply:
  fill(4, "Anna"); click(2)
- Clicking a submit button ends the task, so fill every field first.
- Do not repeat an action that did not work; try another element, zoom, or scroll.
- Reply with one action, or up to 3 separated by ; when you are sure of all of them."""

_INTROS = [
    """You control a web browser to complete a task. You cannot see the screen directly.
A vision model lists what it sees as numbered elements with their centre in pixels:
  [3] "Submit" (text) @ (102, 154)      text it read
  [5] <text box> (text box) @ (90, 110)  object without text
Labels can be wrong (a button may be called "text box"). Text lines are whole lines.""",
    """You are a browser agent. Instead of an image you get a list of elements found by a small
vision model: an id, the text it read or an object name, and the pixel centre, e.g.
  [2] "Log in" (text) @ (40, 88)
  [7] <white rectangle> (white rectangle) @ (95, 120)
The detector makes mistakes: names may be wrong and long text comes as one line.""",
    """Task: operate a web page. Your only view of the page is this list from an imperfect
vision model. Each entry is [id] "text" or <object>, its kind, and @ (x, y) pixel centre.
Treat the object names as hints, not facts. A sentence is reported as a single element.""",
    # --- held out: never used for training data ---
    """You act on a web page you cannot see. A detector describes it as numbered items with
pixel positions. Item names are often inaccurate, and each line of text is one item.""",
]
HELD_OUT = 3
TRAIN_VARIANTS = [0, 1, 2]

_USER_FORMATS = [
    "Task: {goal}\n\nPrevious actions:\n{past}\n\nElements now visible:\n{obs}\n\nNext action?",
    "GOAL: {goal}\nDONE SO FAR:\n{past}\nSCREEN:\n{obs}\nWhat is the single next action?",
    "{obs}\n\nThe list above is the current screen.\nYour task: {goal}\nActions taken:\n{past}\nNext action:",
]


def system_prompt(variant: int, rng: random.Random | None = None) -> str:
    actions = list(_ACTIONS)
    if rng is not None and variant != HELD_OUT:
        done = actions.pop()  # keep done() last, shuffle the rest
        rng.shuffle(actions)
        actions.append(done)
    lines = "\n".join(f"  {a:24s} {d}" for a, d in actions)
    return f"{_INTROS[variant]}\n\nActions:\n{lines}\n\n{_RULES}"


def user_message(goal: str, obs_text: str, history: list[str], fmt: int = 0) -> str:
    past = "\n".join(f"- {a}" for a in history[-5:]) or "- (none)"
    return _USER_FORMATS[fmt].format(goal=goal, past=past, obs=obs_text)


def sample_variant(seed: int, eval_mode: bool) -> tuple[int, int]:
    """(system variant, user format) for an episode; eval uses the held-out system prompt."""
    rng = random.Random(seed)
    return (HELD_OUT if eval_mode else rng.choice(TRAIN_VARIANTS)), rng.randrange(len(_USER_FORMATS))


def chat_prompt(goal: str, obs_text: str, history: list[str], variant: int = 0, fmt: int = 0,
                seed: int | None = None) -> str:
    """Raw Qwen chat template, opened inside <think> (budget forcing via /completions)."""
    rng = random.Random(seed) if seed is not None else None
    return (f"<|im_start|>system\n{system_prompt(variant, rng)}<|im_end|>\n"
            f"<|im_start|>user\n{user_message(goal, obs_text, history, fmt)}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n")
