"""Verifiable Wikipedia (Kiwix ZIM) task helpers for the v2 environment.

Pure functions only: answer normalisation, the exact-match reward and infobox
extraction from article HTML. Used by the derived-task generator, the scripted
smoke test and (later) the environment reward.
"""

from __future__ import annotations

import re
import unicodedata

from bs4 import BeautifulSoup, Tag

_CITE = re.compile(r"\[[^\]]{0,24}\]")
_WS = re.compile(r"\s+")


def normalize_answer(text: str | None) -> str:
    """Canonical form for exact matching: NFKC, no citation marks, casefolded, single spaces."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = _CITE.sub(" ", s)
    s = _WS.sub(" ", s).strip().strip(" .;:").casefold()
    return s


def exact_match_reward(expected: str, answer: str | None) -> float:
    """1.0 iff the normalised answer equals the normalised expected value, else 0.0."""
    expected_n = normalize_answer(expected)
    return 1.0 if expected_n and normalize_answer(answer) == expected_n else 0.0


def _clean_cell(tag: Tag) -> str:
    # Drop reference superscripts, hidden notes and style/script noise before reading text.
    for bad in tag.select("sup, style, script, .noprint, .reference"):
        bad.decompose()
    return _WS.sub(" ", _CITE.sub(" ", tag.get_text(" "))).strip()


def extract_infobox_rows(html: str) -> list[tuple[str, str]]:
    """Return (label, value) pairs from the first-level rows of the article infobox(es)."""
    soup = BeautifulSoup(html, "lxml")
    rows: list[tuple[str, str]] = []
    for table in soup.select("table.infobox"):
        for tr in table.find_all("tr", recursive=False):
            th = tr.find("th", recursive=False)
            td = tr.find("td", recursive=False)
            if th is None or td is None:
                continue
            # Skip rows whose value contains a nested table (images, sub-boxes).
            if td.find("table") is not None:
                continue
            label = _clean_cell(th)
            value = _clean_cell(td)
            if label and value:
                rows.append((label, value))
    return rows


def infobox_value(html: str, label: str) -> str | None:
    """Value of the first infobox row whose label matches `label` (normalised), or None."""
    want = normalize_answer(label)
    for lab, val in extract_infobox_rows(html):
        if normalize_answer(lab) == want:
            return val
    return None
