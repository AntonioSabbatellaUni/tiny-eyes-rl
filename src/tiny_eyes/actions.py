"""Policy action language -> BrowserGym coordinate actions.

The policy only refers to element ids from the observation (or raw pixels).
Everything is resolved to mouse/keyboard events at coordinates: the DOM is never used.

    click(3)                 click the centre of element 3
    click_text(3, "word")    click a word inside element 3's text line
    click_xy(120, 45)        click raw pixel coordinates
    fill(3, "hello")         click element 3, clear it, type the text (one step, for forms)
    type("hello")            type text into the focused field
    press("Enter")           press a key
    scroll("down")           scroll the page ("down" / "up")
    zoom(x, y, 300)          look closer: re-run perception on a 300% crop centred on (x, y).
                             Perception only (the page is untouched); new ids map to page pixels.
    done()                   end the episode
"""
import json
import re

from tiny_eyes.observation import Element

SCROLL_PX = 300

_CALL = re.compile(r"^\s*(\w+)\((.*)\)\s*$", re.S)


class ActionError(ValueError):
    """Unparseable or invalid action (counts as a wasted step, not a crash)."""


def parse(action: str) -> tuple[str, list]:
    m = _CALL.match(action)
    if not m:
        raise ActionError(f"not a call: {action!r}")
    name, args = m.group(1), m.group(2).strip()
    try:
        values = json.loads(f"[{args}]") if args else []
    except json.JSONDecodeError as e:
        raise ActionError(f"bad arguments in {action!r}") from e
    return name, values


def word_x(el: Element, word: str) -> int:
    """Estimate a word's x centre inside a text line box by character position."""
    start = el.label.lower().find(word.lower())
    if start < 0:
        raise ActionError(f"{word!r} not in element {el.id} ({el.label!r})")
    x1, _, x2, _ = el.box
    centre = (start + len(word) / 2) / len(el.label)
    return round(x1 + (x2 - x1) * centre)


MAX_ZOOM = 800


def zoom_args(action: str) -> tuple[int, int, int] | None:
    """(x, y, pct) if `action` is a valid zoom, None if it is another action."""
    name, a = parse(action)
    if name != "zoom":
        return None
    if len(a) != 3 or not all(isinstance(v, (int, float)) for v in a):
        raise ActionError(f"zoom needs (x, y, percent): {action!r}")
    x, y, pct = (int(v) for v in a)
    if not 100 <= pct <= MAX_ZOOM:
        raise ActionError(f"zoom percent must be 100..{MAX_ZOOM}")
    return x, y, pct


def to_browsergym(action: str, els: list[Element]) -> str | None:
    """Translate one browser action. Returns None for done(). zoom() is handled by the env."""
    name, a = parse(action)
    by_id = {e.id: e for e in els}

    def el(i) -> Element:
        if i not in by_id:
            raise ActionError(f"no element {i}")
        return by_id[i]

    if name == "click" and len(a) == 1:
        e = el(a[0])
        return f"mouse_click({e.x}, {e.y})"
    if name == "click_text" and len(a) == 2:
        e = el(a[0])
        return f"mouse_click({word_x(e, a[1])}, {e.y})"
    if name == "click_xy" and len(a) == 2:
        return f"mouse_click({int(a[0])}, {int(a[1])})"
    if name == "fill" and len(a) == 2:
        e = el(a[0])
        return "\n".join([f"mouse_click({e.x}, {e.y})", 'keyboard_press("Control+a")',
                          f"keyboard_type({json.dumps(str(a[1]))})"])
    if name == "scroll" and len(a) == 1 and a[0] in ("down", "up"):
        return f"scroll(0, {SCROLL_PX if a[0] == 'down' else -SCROLL_PX})"
    if name == "type" and len(a) == 1:
        return f"keyboard_type({json.dumps(str(a[0]))})"
    if name == "press" and len(a) == 1:
        return f"keyboard_press({json.dumps(str(a[0]))})"
    if name == "done" and not a:
        return None
    raise ActionError(f"unknown action or wrong arguments: {action!r}")
