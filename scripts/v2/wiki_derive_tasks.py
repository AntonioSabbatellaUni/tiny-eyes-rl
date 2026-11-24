"""Mechanically derive infobox-lookup tasks from a Kiwix ZIM (DERIVED, not WebArena).

Runs on the host that holds the ZIM (libzim + bs4 venv). Deterministic for a
given seed. One task per article (no article appears twice), a single
infobox field per task, answer = the cleaned cell text, checked by exact match.
Split is by article hash, so train and eval never share an article.

Usage (on the ZIM host, from a directory that contains no ZIM-derived files):
    python3 -I wiki_derive_tasks.py --zim /path/file.zim --lib /path/to/v2_wiki.py \
        --out /path/out.json --n-train 32 --n-eval 16 --sample 4000 --seed 20261124
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path

from libzim.reader import Archive

# Single-valued fields that commonly carry short, checkable values.
FIELDS = {
    "Capital", "Largest city", "Official language", "Currency", "Founded", "Headquarters",
    "Founder", "Developer", "Publisher", "Director", "Creator", "Genre", "Country",
    "Location", "Region", "Architect", "Alma mater", "Owner", "Chairman", "Established",
    "Motto", "Head coach", "Stadium", "Leader", "Type", "Industry", "Nickname",
}
MAX_VALUE_CHARS = 40
MAX_VALUE_WORDS = 6
_SPLIT = re.compile(r"\s*[;\n•]\s*")


def load_lib(path: Path):
    spec = importlib.util.spec_from_file_location("v2_wiki", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def ok_value(value: str) -> bool:
    if not value or len(value) > MAX_VALUE_CHARS or len(value.split()) > MAX_VALUE_WORDS:
        return False
    if _SPLIT.search(value) or "[" in value or "{" in value:
        return False
    return bool(re.search(r"[A-Za-z0-9]", value))


def bucket(title: str) -> str:
    h = int(hashlib.sha1(title.encode("utf-8")).hexdigest(), 16)
    return "eval" if h % 3 == 0 else "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zim", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--sample", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()

    wiki = load_lib(Path(args.lib))
    zim = Archive(args.zim)
    book = zim.get_metadata("Name").decode("utf-8") if zim.has_metadata("Name") else ""

    # Collect HTML article paths (non-redirect), then take a seeded sample.
    paths: list[str] = []
    for entry in zim.iterate_by_urls():
        if entry.is_redirect:
            continue
        item = entry.get_item()
        if item.mimetype.startswith("text/html") and not entry.path.startswith(("-", "_")):
            paths.append(entry.path)
    rng = random.Random(args.seed)
    rng.shuffle(paths)
    print(f"html articles: {len(paths)}; sampling {args.sample}", flush=True)

    tasks: list[dict] = []
    per_bucket = {"train": 0, "eval": 0}
    want = {"train": args.n_train, "eval": args.n_eval}
    scanned = 0
    for path in paths[: args.sample]:
        scanned += 1
        entry = zim.get_entry_by_path(path)
        html = bytes(entry.get_item().content).decode("utf-8", errors="replace")
        title = entry.title or path
        split = bucket(title)
        if per_bucket[split] >= want[split]:
            if all(per_bucket[s] >= want[s] for s in want):
                break
            continue
        rows = [(lab, val) for lab, val in wiki.extract_infobox_rows(html)
                if lab in FIELDS and ok_value(val)]
        if not rows:
            continue
        label, value = rows[0]
        tasks.append({
            "id": f"derived-wiki-{hashlib.sha1((path).encode()).hexdigest()[:10]}",
            "split": split,
            "article_title": title,
            "article_path": path,
            "start_url_path": f"/content/{book}/{path}" if book else f"/{path}",
            "field": label,
            "intent": (f"Find the Wikipedia article \"{title}\" and report the value of its "
                       f"infobox field \"{label}\". Answer with the value only."),
            "expected_answer": value,
            "checker": "exact_match_normalized",
            "derived": True,
        })
        per_bucket[split] += 1

    out = {
        "kind": "derived_infobox_lookup",
        "zim": Path(args.zim).name,
        "book": book,
        "seed": args.seed,
        "scanned_articles": scanned,
        "counts": per_bucket,
        "tasks": sorted(tasks, key=lambda t: (t["split"], t["id"])),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(tasks)} tasks {per_bucket} after scanning {scanned} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
