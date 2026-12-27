"""Pure helpers for the WebShop and WebArena-Verified rollout drivers (no browser, no model).

WebShop: the server renders HTML. render_webshop() turns a page into the same kind of text
tree the BrowserGym prompt reads (one line per node, interactive nodes carry a BID), and
webshop_request() maps the frozen policy's actions onto WebShop's own requests:
  click(BID) on a result/option/Buy Now link -> GET/POST the target
  fill(BID, text) on the search box          -> search[text] (submits at once)
Anything else (hover, select_option, press, a stale BID) is an invalid action.

WebArena-Verified: send_msg_to_user('<answer>') is the final-answer action. It is not in the
frozen v2 grammar, so the driver checks for it before parse_reply and this module parses it.
"""
from __future__ import annotations

import ast
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import html
from html.parser import HTMLParser

_CALL = re.compile(r"(\w+)\('([^']*)'(?:,\s*('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"))?\)")
# The quoted answer, with or without parentheses: send_msg_to_user('6') and send_msg_to_user "6"
# (the 0.8B model writes the second form; the answer text is taken as written, no other change).
_FINAL = re.compile(r"\s*send_msg_to_user\s*\(?\s*(['\"])(.*)\1\s*\)?\s*")


class _WebShopTree(HTMLParser):
    def __init__(self, options: dict | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self._options = options or {}
        self.lines: list[str] = []
        self.elements: dict[str, dict] = {}
        self._text: list[str] = []
        self._skip = 0
        self._open: dict | None = None
        self._open_tag = ""
        self._open_text: list[str] = []
        self._forms: list[dict] = []
        self._next = 0

    def _flush(self) -> None:
        text = " ".join(" ".join(self._text).split())
        self._text = []
        if text:
            self.lines.append(text)

    def _emit(self, role: str, name: str, target: str, method: str, label: str = "") -> None:
        self._flush()
        self._next += 1
        bid = str(self._next)
        name = " ".join(name.split())
        self.elements[bid] = {"bid": bid, "role": role, "name": name,
                              "target": target, "method": method}
        self.lines.append(f"[{bid}] {role} " + (label or f"'{name}'"))

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "form":
            self._forms.append(a)
        elif tag == "a" and a.get("href") and not a["href"].startswith("#"):
            self._open, self._open_tag, self._open_text = (
                {"role": "link", "target": a["href"], "method": "GET"}, tag, [])
        elif tag == "button":
            form = self._forms[-1] if self._forms else {}
            post = form.get("method", "get").upper() == "POST" and bool(form.get("action"))
            self._open, self._open_tag, self._open_text = (
                {"role": "button", "target": form.get("action", "") if post else "",
                 "method": "POST" if post else "GET"}, tag, [])
        elif tag == "input":
            kind = a.get("type", "text").lower()
            if kind == "radio":
                group, value = a.get("name", ""), a.get("value", "")
                selected = "checked" in a or str(self._options.get(group)) == value
                label = f"{group} '{' '.join(value.split())}'" + (" (selected)" if selected else "")
                self._emit("radio", value, a.get("data-url", ""), "GET", label)
            elif a.get("name") == "search_query":
                form = self._forms[-1] if self._forms else {}
                self._emit("searchbox", a.get("placeholder") or "search",
                           form.get("action", ""), "SEARCH")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag == "form" and self._forms:
            self._forms.pop()
        elif self._open is not None and tag == self._open_tag:
            el, self._open = self._open, None
            name = " ".join(" ".join(self._open_text).split())
            if tag == "button" and name.lower() == "search":
                return  # the search box submits on fill; its button would be a second route
            if name:
                self._emit(el["role"], name, el["target"], el["method"])

    def handle_data(self, data):
        if self._skip:
            return
        if self._open is not None:
            self._open_text.append(data)
        elif data.strip():
            self._text.append(data.strip())

    def finish(self) -> tuple[str, dict[str, dict]]:
        self.close()
        self._flush()
        return "\n".join(self.lines), self.elements


def open_retry(request, timeout: float, tries: int = 3):
    """urlopen, but a WebShop server error (HTTP 5xx) is tried again: it is not the model's mistake. The last one raises.
    Safe to repeat: a purchase only computes the reward again from the same product and options."""
    for left in range(tries - 1, -1, -1):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as err:
            if err.code < 500 or not left:
                raise
            time.sleep(0.3)


def _url_options(url: str) -> dict:
    """Selected options from an item_page URL's last segment (WebShop literal_evals it)."""
    if "/item_page/" not in url:
        return {}
    try:
        value = ast.literal_eval(urllib.parse.unquote(url.rstrip("/").rsplit("/", 1)[-1]))
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def render_webshop(page: str, url: str = "") -> tuple[str, dict[str, dict]]:
    """Text-mode observation of a WebShop page: visible text plus BID-tagged controls.

    Radios show their option group and whether they are selected (from a checked attribute,
    else from the options segment of the page URL).
    """
    parser = _WebShopTree(_url_options(url))
    parser.feed(page)
    return parser.finish()


def webshop_instruction(page: str) -> str:
    match = re.search(r'id="instruction-text".*?<h4>.*?<br>\s*(.*?)</h4>', page, re.S)
    return html.unescape(re.sub(r"\s+", " ", match.group(1))).strip() if match else ""


def webshop_reward(page: str) -> float | None:
    match = re.search(r'id="reward">.*?<pre>\s*([-0-9.eE]+)\s*</pre>', page, re.S)
    return float(match.group(1)) if match else None


def webshop_request(action: str, elements: dict[str, dict]) -> dict | None:
    """Map a permitted v2 action onto a WebShop request.

    Returns {"noop": True} for a click on the search box (focus), None when WebShop has no
    such action (hover, select_option, press, a stale BID, fill on a non-search element).
    """
    m = _CALL.fullmatch(action.strip())
    if not m:
        return None
    try:  # quoted text may hold an escape Python rejects (fill('1', "\\x")): not an action
        verb, bid, arg = m.group(1), m.group(2), m.group(3) and ast.literal_eval(m.group(3))
    except (ValueError, SyntaxError):
        return None
    el = elements.get(bid)
    if el is None:
        return None
    if verb == "click":
        if el["role"] == "searchbox":
            return {"noop": True}  # focusing the box changes nothing on WebShop
        if el["role"] in ("link", "radio"):
            return {"method": "GET", "target": el["target"], "search": None}
        if el["role"] == "button" and el["method"] == "POST" and el["target"]:
            return {"method": "POST", "target": el["target"], "search": None}
        return None
    if verb == "fill" and el["role"] == "searchbox" and arg:
        return {"method": "POST", "target": el["target"], "search": arg}
    return None


def final_answer(reply: str) -> str | None:
    """The answer inside a send_msg_to_user('...') line of a reply, or None."""
    for line in reply.splitlines():
        m = _FINAL.fullmatch(line)
        if m:
            return m.group(2)
    return None


def retrieved_data(answer: str) -> list:
    """AgentResponseEvaluator payload: JSON when the answer parses, else the raw string."""
    try:
        value = json.loads(answer)
    except ValueError:
        return [answer.strip()]
    return value if isinstance(value, list) else [value]


def reward_key(r) -> float:
    """Rewards that compare equal after this rounding are one GRPO outcome."""
    return round(float(r or 0), 6)


def is_mixed(rewards: list[float]) -> bool:
    """A GRPO group carries signal only when its samples do not all share one reward."""
    return len({reward_key(r) for r in rewards}) > 1
