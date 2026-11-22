"""Turn Mirage output into the text observation the policy reads.

Mirage boxes are normalized to 0-1000; the policy gets pixel centres so its
actions (click at x, y) map straight to mouse coordinates.
"""
from dataclasses import dataclass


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
             offset: tuple[int, int] = (0, 0)) -> list[Element]:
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
    ox, oy = offset
    els = []
    for i, (_, kind, label, bbox) in enumerate(out[:max_items], start=1):
        x, y = to_pixels(bbox, width, height)
        x1, y1, x2, y2 = box_pixels(bbox, width, height)
        els.append(Element(i, kind, label, x + ox, y + oy, (x1 + ox, y1 + oy, x2 + ox, y2 + oy)))
    return els


def render(els: list[Element]) -> str:
    lines = []
    for e in els:
        name = f'"{e.label}"' if e.label else f"<{e.kind}>"
        lines.append(f"[{e.id}] {name} ({e.kind}) @ ({e.x}, {e.y})")
    return "\n".join(lines)
