"""Turn Mirage output into the text observation the policy reads.

Mirage boxes are normalized to 0-1000; the policy gets pixel centres so its
actions (click at x, y) map straight to mouse coordinates.
"""
import os
from dataclasses import dataclass

# An object whose centre is within this many page px of a text's centre is the same thing
# (e.g. the Submit button Mirage calls "text box"): shown once, as `"Submit" (text/text box)`.
# 0 disables. Env override for A/B evals.
MERGE_PX = int(os.environ.get("TINY_EYES_MERGE_PX", "8"))


@dataclass(frozen=True)
class Element:
    id: int
    kind: str  # "text" or the Mirage object name (e.g. "button")
    label: str
    x: int  # pixel centre
    y: int
    box: tuple[int, int, int, int] = (0, 0, 0, 0)  # pixel x1, y1, x2, y2


def to_pixels(bbox: list[float], width: int, height: int) -> tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return round((x1 + x2) / 2 * width / 1000), round((y1 + y2) / 2 * height / 1000)


def box_pixels(bbox: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (round(x1 * width / 1000), round(y1 * height / 1000),
            round(x2 * width / 1000), round(y2 * height / 1000))


def zoom_box(cx: int, cy: int, pct: int, width: int, height: int) -> tuple[int, int, int, int]:
    """Crop window for a zoom of `pct`% (200 = 2x) centred on (cx, cy), clamped to the page."""
    if pct <= 100:
        return 0, 0, width, height
    w, h = round(width * 100 / pct), round(height * 100 / pct)
    x1 = min(max(cx - w // 2, 0), width - w)
    y1 = min(max(cy - h // 2, 0), height - h)
    return x1, y1, x1 + w, y1 + h


def elements(mirage: dict, width: int, height: int, max_items: int = 60,
             offset: tuple[int, int] = (0, 0), merge_px: int | None = None) -> list[Element]:
    """Text first (most clickable things have a label), then unlabeled objects.

    `width`/`height` are the size of the analysed image in page pixels; `offset` is its
    top-left corner on the page (non-zero for a zoomed crop), so ids stay clickable.
    """
    out: list[tuple[float, str, str, list[float]]] = []
    for t in mirage.get("text", []):
        out.append((t.get("score", 0.0), "text", t["string"], t["bbox"]))
    for o in mirage.get("objects", []):
        out.append((o.get("score", 0.0) - 1.0, o["name"], "", o["bbox"]))  # rank after text
    out.sort(key=lambda r: r[0], reverse=True)
    out = _merge(out, width, height, MERGE_PX if merge_px is None else merge_px)
    ox, oy = offset
    els = []
    for i, (_, kind, label, bbox) in enumerate(out[:max_items], start=1):
        x, y = to_pixels(bbox, width, height)
        x1, y1, x2, y2 = box_pixels(bbox, width, height)
        els.append(Element(i, kind, label, x + ox, y + oy, (x1 + ox, y1 + oy, x2 + ox, y2 + oy)))
    return els


def _merge(rows, width, height, px):
    """Fold each object onto a text with (almost) the same centre: one id, kind 'text/<obj>'.

    The point clicked is the same, so nothing becomes unreachable; it only removes a second id
    for one spot (Mirage often puts a 'text box' on a button's label).
    """
    if px <= 0:
        return rows
    texts = [list(r) for r in rows if r[1] == "text"]
    centres = [to_pixels(t[3], width, height) for t in texts]
    kept = []
    for r in rows:
        if r[1] == "text":
            continue
        cx, cy = to_pixels(r[3], width, height)
        near = [i for i, (tx, ty) in enumerate(centres)
                if abs(tx - cx) <= px and abs(ty - cy) <= px and "/" not in texts[i][1]]
        if near:
            i = min(near, key=lambda i: abs(centres[i][0] - cx) + abs(centres[i][1] - cy))
            texts[i][1] = f"text/{r[1]}"
        else:
            kept.append(r)
    return [tuple(t) for t in texts] + kept


def render(els: list[Element]) -> str:
    lines = []
    for e in els:
        name = f'"{e.label}"' if e.label else f"<{e.kind}>"
        lines.append(f"[{e.id}] {name} ({e.kind}) @ ({e.x}, {e.y})")
    return "\n".join(lines)
