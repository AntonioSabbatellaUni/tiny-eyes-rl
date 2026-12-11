"""Deterministic AXTree observation compressor for the v2 agent (no model, no randomness).

One module for training (env server -> train/v2_agent_loop.py), screening (scripts/v2/miniwob_screen.py)
and the demo (v2_demo). Input: BrowserGym's standard flatten_axtree_to_str text plus the
extra_element_properties it was built with (bbox, visibility, clickable) and the focused BID.
If the standard text fits the token budget it is returned unchanged. Otherwise each stage runs,
and stops as soon as the text fits:

  1 truncate   names of long text nodes (StaticText, paragraph-like) keep their first and last 20
               words: "[… N words omitted, read_element(<bid>)]". The BID is the node's own, or
               its nearest ancestor's when the text has none.
  2 structure  drop generic/none/presentation lines with neither a name nor a BID, and repeated
               StaticText already printed above.
  3 spatial    drop non-interactive content in priority order: off-viewport text and structure
               first (farthest first), then visible text (bottom-up).
  4 omit       drop interactive elements: off-viewport first, then visible (bottom-up). The focused
               element is never dropped. A final line says how many were omitted.

Guarantees: bids of kept nodes are printed exactly as the standard output prints them (never
renumbered); no interactive node is dropped while non-interactive text is still shown; roles,
labels, values and states of kept nodes are unchanged except the truncated name text.

Omitted content stays reachable through ObsIndex (the same index the env server keeps per lease):
  read_element(bid, offset=0, limit=500)  full text of one node, in character chunks
  find_text(query)                        matching snippets, each with its nearest BID

Budget: DEFAULT_BUDGET_TOKENS counts the accessibility-tree text only (not goal, URL or the
system prompt), with the model's own tokenizer (TINY_EYES_OBS_TOKENIZER, default
runs/v2-smoke/hf/tokenizer.json). If that tokenizer cannot be loaded the count falls back to
chars/4 and the result says so in `token_counter`.

Trajectory history (HISTORY_MODES): "full" keeps every earlier observation (old behaviour);
"latest" keeps only the newest observation and replaces earlier ones by history_summary().
"""
from __future__ import annotations

import ast
import functools
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DEFAULT_BUDGET_TOKENS = 3000
TRUNCATE_WORDS = 20  # words kept at each end of a long text name
TRUNCATE_OVER_WORDS = 2 * TRUNCATE_WORDS  # names with more words than this are truncated
VISIBLE_THRESHOLD = 0.5  # BrowserGym's own visibility ratio (fraction of the node in the viewport)
DEFAULT_TOKENIZER = Path(__file__).resolve().parents[2] / "runs/v2-smoke/hf/tokenizer.json"
HISTORY_MODES = ("full", "latest")
HISTORY_DEFAULT = "latest"  # demo and screening; training keeps "full" until it is wired (see loop)
OMIT_LINE = "[… {k} nodes omitted; use find_text(query) or scroll]"
FIND_LIMIT = 10
READ_LIMIT_DEFAULT = 500
READ_LIMIT_MAX = 2000

INTERACTIVE_ROLES = frozenset({
    "link", "button", "textbox", "searchbox", "combobox", "checkbox", "radio", "menuitem",
    "menuitemcheckbox", "menuitemradio", "option", "tab", "switch", "slider", "spinbutton",
    "listbox", "treeitem",
})
TEXT_TRUNCATE_ROLES = frozenset({"StaticText", "paragraph", "blockquote", "note", "article"})
REDUNDANT_ROLES = frozenset({"generic", "none", "presentation", "presentational"})

# group = drop order (lower goes first). 0/1 are stage 3 (non-interactive); 2/3 are stage 4.
_GROUP_STRUCT_OR_OFF_TEXT, _GROUP_VISIBLE_TEXT, _GROUP_OFF_INTERACTIVE, _GROUP_VISIBLE_INTERACTIVE = 0, 1, 2, 3

_LINE = re.compile(r"^(\t*)(?:\[([^\]]*)\] )?([A-Za-z][A-Za-z0-9_]*)(.*)$")
_BID_IN_TEXT = re.compile(r"(?m)^\s*\[(?!…)([^\]]+)\]")  # line-start BIDs; the omit line is not a BID


# ---------------------------------------------------------------- token counting

@dataclass(frozen=True)
class TokenCounter:
    count: Callable[[str], int]
    label: str  # "model:<path>" or "chars/4 fallback (<reason>)"

    @property
    def is_model(self) -> bool:
        return self.label.startswith("model:")


def fallback_counter(reason: str) -> TokenCounter:
    return TokenCounter(lambda text: math.ceil(len(text) / 4), f"chars/4 fallback ({reason})")


@functools.lru_cache(maxsize=4)
def model_counter(path: str) -> TokenCounter:
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(path)
    except Exception as exc:  # noqa: BLE001 - any load failure is reported, never hidden
        return fallback_counter(f"{type(exc).__name__}: {str(exc)[:80]}")
    return TokenCounter(lambda text: len(tok.encode(text, add_special_tokens=False).ids),
                        f"model:{path}")


def default_counter() -> TokenCounter:
    return model_counter(os.environ.get("TINY_EYES_OBS_TOKENIZER", str(DEFAULT_TOKENIZER)))


def default_budget() -> int:
    return int(os.environ.get("TINY_EYES_OBS_BUDGET_TOKENS", DEFAULT_BUDGET_TOKENS))


# ---------------------------------------------------------------- parsed nodes

@dataclass
class Line:
    idx: int
    depth: int
    bid: str | None
    role: str
    name: str | None  # Python str from the repr in the standard output; None when not printed
    rest: str  # everything after the name literal (value=..., states), unchanged
    raw: str  # the standard output line
    parent: int | None = None
    children: list[int] = field(default_factory=list)

    @property
    def has_name(self) -> bool:
        return bool(self.name and self.name.strip())

    def render(self, name: str | None) -> str:
        if name == self.name:
            return self.raw
        head = "\t" * self.depth + (f"[{self.bid}] " if self.bid is not None else "") + self.role
        return head + (f" {name!r}" if name is not None else "") + self.rest


def _name_literal(rest: str) -> tuple[str | None, str]:
    """Parse a leading ' 'text'' literal (as repr prints it). Returns (name, remaining text)."""
    if len(rest) < 3 or rest[0] != " " or rest[1] not in "'\"":
        return None, rest
    quote, i = rest[1], 2
    while i < len(rest):
        if rest[i] == "\\":
            i += 2
            continue
        if rest[i] == quote:
            break
        i += 1
    else:
        return None, rest
    try:
        name = ast.literal_eval(rest[1:i + 1])
    except (ValueError, SyntaxError):
        return None, rest
    return (name if isinstance(name, str) else None), rest[i + 1:]


def parse_lines(tree: str) -> list[Line]:
    lines: list[Line] = []
    stack: list[int] = []  # indices of the open ancestors, one per depth
    for raw in tree.split("\n"):
        if not raw.strip():
            continue
        match = _LINE.match(raw)
        if match:
            tabs, bid, role, tail = match.groups()
            name, rest = _name_literal(tail)
            depth = len(tabs)
            line = Line(len(lines), depth, bid, role, name, rest, raw)
        else:  # not a standard node line: keep it as a bidless structural line at its depth
            depth = len(raw) - len(raw.lstrip("\t"))
            line = Line(len(lines), depth, None, "", None, raw.lstrip("\t"), raw)
        del stack[depth:]
        if stack:
            line.parent = stack[-1]
            lines[stack[-1]].children.append(line.idx)
        stack.append(line.idx)
        lines.append(line)
    return lines


def _text_bearing(line: Line) -> bool:
    return line.role == "StaticText" or line.has_name


# ---------------------------------------------------------------- index for read/find

class ObsIndex:
    """Full (uncompressed) node texts of one observation: what read_element and find_text serve."""

    def __init__(self, lines: list[Line], props: dict | None = None):
        self.lines = lines
        self.by_bid = {line.bid: line for line in lines if line.bid is not None}
        self.props = props or {}

    def _nearest_bid(self, idx: int) -> str | None:
        while idx is not None:
            if self.lines[idx].bid is not None:
                return self.lines[idx].bid
            idx = self.lines[idx].parent
        return None

    def _subtree_texts(self, idx: int) -> list[str]:
        out: list[str] = []
        for cid in self.lines[idx].children:
            child = self.lines[cid]
            sub = self._subtree_texts(cid)
            if child.role == "StaticText":
                if child.has_name:
                    out.append(child.name.strip())
            elif child.has_name and not sub:  # a labelled leaf (link, button, image) speaks for itself
                out.append(child.name.strip())
            out.extend(sub)
        return out

    def full_text(self, line: Line) -> str:
        """All text of one node: its own text, or the text under it with repeats collapsed."""
        if line.role == "StaticText" or (line.has_name and not line.children):
            return line.name.strip()
        pieces = self._subtree_texts(line.idx)
        if not pieces and line.has_name:
            return line.name.strip()
        collapsed: list[str] = []
        for piece in pieces:
            if not collapsed or collapsed[-1] != piece:
                collapsed.append(piece)
        return " ".join(collapsed)

    def read_element(self, bid: str, offset: int = 0, limit: int = READ_LIMIT_DEFAULT) -> str:
        line = self.by_bid.get(str(bid))
        if line is None:
            return f"error: no element with BID {bid!r} in the current observation"
        offset = max(0, int(offset))
        limit = min(max(1, int(limit)), READ_LIMIT_MAX)
        text = self.full_text(line)
        head = f"[{line.bid}] {line.role}"
        if not text:
            return f"{head}: [no text]"
        chunk = text[offset:offset + limit]
        end = offset + len(chunk)
        if end >= len(text):
            trailer = f"[chars {offset}-{end} of {len(text)}; end of element text]"
        else:
            trailer = f"[chars {offset}-{end} of {len(text)}; next: read_element('{line.bid}', {end}, {limit})]"
        return f"{head}: {chunk}\n{trailer}"

    def run_tool(self, call: dict) -> str:
        """Answer a parsed observation call (tiny_eyes.v2_policy.parse_observation_call)."""
        if call["tool"] == "read_element":
            return self.read_element(call["bid"], call.get("offset", 0),
                                     call.get("limit", READ_LIMIT_DEFAULT))
        return self.find_text(call["query"])

    def find_text(self, query: str, limit: int = FIND_LIMIT) -> str:
        needle = " ".join(str(query).split()).lower()
        if not needle:
            return "error: find_text needs a non-empty query"
        hits: list[str] = []
        seen: set[tuple] = set()
        for line in self.lines:
            if not _text_bearing(line):
                continue
            text = " ".join(line.name.split()) if line.has_name else ""
            pos = text.lower().find(needle)
            if pos < 0:
                continue
            bid = self._nearest_bid(line.idx)
            key = (bid, text)
            if key in seen:
                continue
            seen.add(key)
            start, stop = max(0, pos - 60), min(len(text), pos + len(needle) + 60)
            snippet = ("…" if start else "") + text[start:stop] + ("…" if stop < len(text) else "")
            hits.append(f"[{bid}] {line.role}: {snippet}" if bid is not None
                        else f"(no BID) {line.role}: {snippet}")
            if len(hits) >= limit:
                break
        if not hits:
            return f"no matches for {query!r}"
        return "\n".join(hits)


# ---------------------------------------------------------------- compression

@dataclass(frozen=True)
class Compressed:
    text: str
    tokens: int
    original_tokens: int
    budget: int
    stages: tuple[str, ...]  # subset of ("truncate", "structure", "spatial", "omit")
    omitted: int  # content nodes removed by stage 3/4 (each reachable via find_text)
    words_omitted: int  # words removed from long text by stage 1
    deduped: int  # repeated StaticText lines removed by stage 2
    over_budget: bool  # even the most compressed form does not fit the budget
    token_counter: str
    all_bids: frozenset
    interactive_bids: frozenset
    index: ObsIndex = field(repr=False, compare=False)

    @property
    def kept_bids(self) -> frozenset:
        return frozenset(_BID_IN_TEXT.findall(self.text))


_SOM_RECTS_JS = """([attr, bids]) => [innerWidth, innerHeight, bids.flatMap(b => {
    const e = document.querySelector(`[${attr}="${CSS.escape(b)}"]`);
    if (!e) return [];
    const r = e.getBoundingClientRect();
    return [[b, r.x, r.y, r.width, r.height]];
})]"""


def som_boxes(rects, image_size: tuple[int, int], viewport: tuple[float, float]) -> dict:
    """Pure mapping: viewport CSS rects [(bid, x, y, w, h)] -> {bid: {"bbox"}} in image pixels.

    factor = image size / window.innerWidth|innerHeight (BrowserGym's screenshot scale); rects not
    fully inside the viewport are skipped.
    """
    (img_w, img_h), (vw, vh) = image_size, viewport
    sx, sy = img_w / vw, img_h / vh
    return {str(b): {"set_of_marks": True, "bbox": [x * sx, y * sy, w * sx, h * sy]}
            for b, x, y, w, h in rects
            if w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= vw and y + h <= vh}


def som_png(image, page, props: dict | None, bids) -> bytes:
    """Set-of-marks PNG: the screenshot (RGB array or PIL image) with the shown BIDs drawn on it.

    Marks BIDs in `bids` (the tree the model sees) that props mark clickable or set_of_marks
    (MiniWoB's CSS icons are clickable but not flagged); geometry is read fresh from `page` (sync
    Playwright) now, as viewport CSS rects of the BrowserGym `bid` attribute, then mapped by
    som_boxes. TINY_EYES_V2_SCREENSHOT_SOM=0 returns the plain PNG.
    """
    import io

    import numpy as np
    from PIL import Image

    image = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    wanted = sorted(str(b) for b, p in (props or {}).items()
                    if str(b) in bids and (p.get("clickable") or p.get("set_of_marks")))
    if os.environ.get("TINY_EYES_V2_SCREENSHOT_SOM", "1") != "0" and wanted:
        from browsergym.core.constants import BROWSERGYM_ID_ATTRIBUTE
        from PIL import ImageDraw, ImageFont

        try:  # best effort: a page navigating or closing after capture keeps the plain screenshot
            vw, vh, rects = page.evaluate(_SOM_RECTS_JS, [BROWSERGYM_ID_ATTRIBUTE, wanted])
        except Exception:  # noqa: BLE001
            vw, vh, rects = 1, 1, []
        marks = som_boxes(rects, (image.shape[1], image.shape[0]), (vw, vh))
        out = Image.fromarray(image)
        draw, font = ImageDraw.Draw(out), ImageFont.load_default(size=9)
        for bid, mark in marks.items():  # 1 px outline, label outside the box: pixels stay visible
            x, y, w, h = mark["bbox"]
            draw.rectangle((x - 1, y - 1, x + w, y + h), outline=(255, 0, 0))
            _, top, tw, th = draw.textbbox((0, 0), bid, font=font)
            ly = y - 2 - th if y - 2 - th >= 0 else min(y + h + 2, out.height - th)  # above, else below
            lx = min(x, out.width - tw - 2)
            draw.rectangle((lx, ly + top - 1, lx + tw + 1, ly + th), fill=(0, 0, 0))
            draw.text((lx + 1, ly), bid, font=font, fill=(255, 255, 255))
        image = out
    buf = io.BytesIO()
    (image if isinstance(image, Image.Image) else Image.fromarray(image)).save(buf, format="PNG")
    return buf.getvalue()


def compress_observation(tree: str, props: dict | None = None, focused: str | None = None, *,
                         budget: int | None = None,
                         count_tokens: Callable[[str], int] | None = None,
                         counter_label: str | None = None) -> Compressed:
    """Compress one standard flatten_axtree_to_str text (see module docstring).

    props: BrowserGym extra_element_properties {bid: {"visibility", "bbox", "clickable"}} or None.
    focused: focused element BID or None. count_tokens/counter_label are injectable for tests;
    default is the model tokenizer (fallback chars/4, flagged in token_counter).
    """
    if count_tokens is None:
        counter = default_counter()
        count_tokens, label = counter.count, counter.label
    else:
        label = counter_label or "injected"
    budget = default_budget() if budget is None else int(budget)
    props = props or {}
    focused = str(focused) if focused is not None else None

    lines = parse_lines(tree)
    index = ObsIndex(lines, props)
    all_bids = frozenset(line.bid for line in lines if line.bid is not None)
    interactive = frozenset(line.bid for line in lines if _is_interactive(line, props))
    original_tokens = count_tokens(tree)

    def done(text, stages, omitted=0, words=0, deduped=0, over=False, tokens=None):
        return Compressed(text=text, tokens=count_tokens(text) if tokens is None else tokens,
                          original_tokens=original_tokens, budget=budget, stages=tuple(stages),
                          omitted=omitted, words_omitted=words, deduped=deduped, over_budget=over,
                          token_counter=label, all_bids=all_bids, interactive_bids=interactive,
                          index=index)

    if original_tokens <= budget:
        return done(tree, (), tokens=original_tokens)

    # stage 1: truncate long text names (own name only; the link/button label is never shortened)
    names: dict[int, str | None] = {line.idx: line.name for line in lines}
    words_omitted = 0
    for line in lines:
        if line.name is None or line.role not in TEXT_TRUNCATE_ROLES:
            continue
        words = line.name.split()
        if len(words) <= TRUNCATE_OVER_WORDS:
            continue
        omitted_n = len(words) - 2 * TRUNCATE_WORDS
        words_omitted += omitted_n
        ref = _ref_bid(index, line.idx)
        marker = (f"[… {omitted_n} words omitted, read_element({ref!r})]" if ref is not None
                  else f"[… {omitted_n} words omitted, find_text({' '.join(words[TRUNCATE_WORDS:TRUNCATE_WORDS + 3])!r})]")
        names[line.idx] = " ".join(words[:TRUNCATE_WORDS]) + " " + marker + " " + " ".join(words[-TRUNCATE_WORDS:])
    stage_names = ["truncate"] if words_omitted else []

    def render_lines(keep: list[int], names_map: dict, marker_k: int = 0) -> str:
        body = "\n".join(lines[i].render(names_map[i]) for i in keep)
        if marker_k:
            body += ("\n" if body else "") + OMIT_LINE.format(k=marker_k)
        return body

    keep = [line.idx for line in lines]
    text = render_lines(keep, names)
    tokens = count_tokens(text)
    if tokens <= budget:
        return done(text, stage_names, words=words_omitted, tokens=tokens)

    # stage 2: redundant structure without name or BID, and repeated StaticText
    seen_text: set[str] = set()
    deduped = 0
    kept2: list[int] = []
    for line in lines:
        if line.bid is None and line.role in REDUNDANT_ROLES and not line.has_name:
            continue
        if line.bid is None and line.role == "StaticText" and line.name:
            if line.name in seen_text:
                deduped += 1
                continue
            seen_text.add(line.name)
        kept2.append(line.idx)
    text = render_lines(kept2, names)
    tokens = count_tokens(text)
    if len(kept2) < len(lines):
        stage_names.append("structure")
    if tokens <= budget:
        return done(text, stage_names, words=words_omitted, deduped=deduped, tokens=tokens)

    # stages 3 and 4: drop in priority order, the lowest-priority node first
    positions = _positions(lines, props)
    groups: dict[int, int | None] = {}
    for idx in kept2:
        groups[idx] = _drop_group(lines[idx], focused, interactive, positions)
    droppable = [idx for idx in kept2 if groups[idx] is not None]
    droppable.sort(key=lambda idx: (groups[idx], -_y(positions, idx), -idx))
    n_text = sum(1 for idx in droppable if groups[idx] in (_GROUP_STRUCT_OR_OFF_TEXT, _GROUP_VISIBLE_TEXT))

    def build(k: int) -> tuple[str, int]:
        gone = set(droppable[:k])
        content = sum(1 for i in gone if lines[i].bid is not None or lines[i].has_name)
        keep_now = [i for i in kept2 if i not in gone]
        return render_lines(keep_now, names, content), content

    lo, hi = 0, len(droppable)
    best_text, best_k = None, None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate, _ = build(mid)
        if count_tokens(candidate) <= budget:
            best_text, best_k, hi = candidate, mid, mid - 1
        else:
            lo = mid + 1
    over = best_text is None
    if over:
        best_k = len(droppable)
        best_text, _ = build(best_k)
    omitted = sum(1 for i in droppable[:best_k] if lines[i].bid is not None or lines[i].has_name)
    if min(best_k, n_text):
        stage_names.append("spatial")  # non-interactive content dropped
    if best_k > n_text:
        stage_names.append("omit")  # interactive content dropped too
    return done(best_text, stage_names, omitted=omitted, words=words_omitted, deduped=deduped,
                over=over, tokens=count_tokens(best_text))


def _ref_bid(index: ObsIndex, idx: int) -> str | None:
    return index._nearest_bid(idx)


def _is_interactive(line: Line, props: dict) -> bool:
    if line.bid is None:
        return False
    if line.role in INTERACTIVE_ROLES:
        return True
    return bool(props.get(line.bid, {}).get("clickable"))


def _positions(lines: list[Line], props: dict) -> dict[int, tuple[float | None, bool | None]]:
    """Per line: (top y of the nearest own-or-ancestor box, visible?) in document coordinates."""
    out: dict[int, tuple[float | None, bool | None]] = {}
    for line in lines:
        own = props.get(line.bid) if line.bid is not None else None
        if own is not None:
            box = own.get("bbox")
            y = float(box[1]) if box else None
            visible = float(own.get("visibility", 0.0)) >= VISIBLE_THRESHOLD
            out[line.idx] = (y, visible)
        elif line.parent is not None and line.parent in out:
            out[line.idx] = out[line.parent]
        else:
            out[line.idx] = (None, None)
    return out


def _y(positions: dict, idx: int) -> float:
    y = positions[idx][0]
    return math.inf if y is None else y


def _drop_group(line: Line, focused: str | None, interactive: frozenset,
                positions: dict) -> int | None:
    """Drop group for a line (lower first), or None when it is never dropped (focused)."""
    if line.bid is not None and line.bid == focused:
        return None
    visible = positions[line.idx][1] is True
    if line.bid is not None and line.bid in interactive:
        return _GROUP_VISIBLE_INTERACTIVE if visible else _GROUP_OFF_INTERACTIVE
    if _text_bearing(line) and visible:
        return _GROUP_VISIBLE_TEXT
    return _GROUP_STRUCT_OR_OFF_TEXT


def flatten_tree(axtree: dict, props: dict | None) -> str:
    """BrowserGym's flatten_axtree_to_str, but clickable `generic` nodes (span/div links, rows,
    +/- controls) keep their line and BID. BrowserGym drops attribute-less generics before it
    looks at with_clickable, so we tag those nodes with a `clickable` AX property on a copy;
    they print as `[bid] generic, clickable=True`. Every other line is unchanged."""
    from browsergym.utils.obs import flatten_axtree_to_str

    nodes = []
    for node in axtree["nodes"]:
        bid = node.get("browsergym_id")
        if (node.get("role", {}).get("value") == "generic" and bid is not None
                and (props or {}).get(bid, {}).get("clickable")):
            node = {**node, "properties": [*node.get("properties", []),
                                           {"name": "clickable", "value": {"value": True}}]}
        nodes.append(node)
    return flatten_axtree_to_str({**axtree, "nodes": nodes})


def compress_browsergym_obs(obs: dict, *, budget: int | None = None,
                            count_tokens: Callable[[str], int] | None = None,
                            counter_label: str | None = None) -> Compressed:
    """Convenience for a BrowserGym observation dict (axtree_object, extra_element_properties,
    focused_element_bid). Flattens with flatten_tree (BrowserGym's standard output + clickable generics)."""
    tree = flatten_tree(obs["axtree_object"], obs.get("extra_element_properties"))
    return compress_observation(tree, obs.get("extra_element_properties"),
                                obs.get("focused_element_bid"), budget=budget,
                                count_tokens=count_tokens, counter_label=counter_label)


# ---------------------------------------------------------------- trajectory history

def resolve_history(mode: str) -> str:
    mode = mode or HISTORY_DEFAULT
    if mode not in HISTORY_MODES:
        raise ValueError(f"unknown observation history mode: {mode} (expected one of {HISTORY_MODES})")
    return mode


def history_summary(url: str, title: str, action: str | None) -> str:
    """One line that replaces an earlier observation in the 'latest' history mode."""
    shown = f'"{title}"' if title else "untitled"
    return f"[earlier page omitted: {url} {shown}; action taken: {action or 'none'}]"


def page_history(history: list[dict], page_start: int, budget: int) -> list[dict]:
    """Keep the current page and all its lookups. Image bytes are not text tokens.

    Over budget: earlier pages' observations are omitted; if still over, the oldest lookups of
    this page too. Assistant calls, the first user message (goal) and the latest observation stay."""
    def size(messages: list[dict]) -> int:
        return sum(len(body) if isinstance(body, str) else sum(
            len(part.get("text", "")) if part.get("type") == "text" else 4096 for part in body)
            for body in (m["content"] for m in messages))

    if size(history) <= budget:
        return history
    omitted = {"content": "[previous observation omitted]"}
    goal = next((i for i, m in enumerate(history) if m["role"] == "user"), None)
    latest = max((i for i, m in enumerate(history) if m["role"] != "assistant"), default=None)
    # Keep original assistant calls exactly once. Never let a bare read replace the goal.
    out = [m if i >= page_start or m["role"] == "assistant" or i == goal else {**m, **omitted}
           for i, m in enumerate(history)]
    for i, m in enumerate(out):
        if size(out) <= budget:
            break
        if i >= page_start and m["role"] != "assistant" and i not in (goal, latest):
            out[i] = {**m, **omitted}
    return out


def cap_history(history: list[dict], mode: str) -> list[dict]:
    """Chat history with earlier observations cut down (mode "latest"); "full" returns it unchanged.

    Every user/tool message but the newest one is replaced by history_summary(URL, action taken): the
    URL is read from its "Current URL:" line, the action from the assistant message after it.
    Rebuilt per turn, so it works on any prompt builder that keeps a message list.
    """
    if resolve_history(mode) == "full":
        return history
    obs_roles = ("user", "tool")
    newest = max((i for i, m in enumerate(history) if m.get("role") in obs_roles), default=None)
    out: list[dict] = []
    for i, message in enumerate(history):
        if message.get("role") not in obs_roles or i == newest:
            out.append(message)
            continue
        text = message.get("content", "")
        text = text if isinstance(text, str) else " ".join(
            part.get("text", "") for part in text if isinstance(part, dict))
        url = re.search(r"Current URL: (.*)", text)
        follow = history[i + 1] if i + 1 < len(history) else {}
        action = follow.get("content") if follow.get("role") == "assistant" else None
        out.append({"role": message["role"], "content": history_summary(
            url.group(1).strip() if url else "", "", str(action).strip() if action else None)})
    return out


def tree_bids(text: str) -> set[str]:
    """BIDs printed at line starts (the omit line and any "[… …]" text are not BIDs)."""
    return set(_BID_IN_TEXT.findall(text))


__all__ = [
    "Compressed", "ObsIndex", "TokenCounter", "compress_observation", "compress_browsergym_obs",
    "default_budget", "default_counter", "fallback_counter", "history_summary", "parse_lines",
    "resolve_history", "tree_bids", "cap_history", "HISTORY_DEFAULT",
]
