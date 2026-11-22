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


def elements(mirage: dict, width: int, height: int, max_items: int = 60) -> list[Element]:
    """Text first (most clickable things have a label), then unlabeled objects."""
    out: list[tuple[float, str, str, list[float]]] = []
    for t in mirage.get("text", []):
        out.append((t.get("score", 0.0), "text", t["string"], t["bbox"]))
    for o in mirage.get("objects", []):
        out.append((o.get("score", 0.0) - 1.0, o["name"], "", o["bbox"]))  # rank after text
    out.sort(key=lambda r: r[0], reverse=True)
    return [
        Element(i, kind, label, *to_pixels(bbox, width, height), box_pixels(bbox, width, height))
        for i, (_, kind, label, bbox) in enumerate(out[:max_items], start=1)
    ]


def render(els: list[Element]) -> str:
    lines = []
    for e in els:
        name = f'"{e.label}"' if e.label else f"<{e.kind}>"
        lines.append(f"[{e.id}] {name} ({e.kind}) @ ({e.x}, {e.y})")
    return "\n".join(lines)
