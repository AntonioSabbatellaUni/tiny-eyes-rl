"""Offline check: does each action's verb fit the element it targets? No model calls.

Reads demo trajectory files (runs/v2-demo/trajectories/*/trajectory.jsonl: one `step` line per action,
with the tree the model saw) and counts, per model, actions whose verb does not fit the target's role:
fill/clear on a non-text element, select_option on a non-dropdown, press with a non-key argument.
A wrong-but-fitting target (a price typed into the search box) is not caught here.

    python scripts/v2/action_type_check.py runs/v2-demo/trajectories/*/trajectory.jsonl
"""
import json
import re
import sys
from collections import defaultdict

TEXT_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
SELECT_ROLES = {"combobox", "listbox"}
_CALL = re.compile(r"(\w+)\('([^']*)'(?:,\s*['\"](.*)['\"])?\)$", re.S)
_KEY = re.compile(r"(?:(?:Control|Shift|Alt|Meta|ControlOrMeta)\+)*(?:.|Enter|Tab|Escape|Backspace|Delete|Space|"
                  r"Insert|Home|End|PageUp|PageDown|Arrow(?:Up|Down|Left|Right)|F(?:[1-9]|1[0-2]))", re.S)


def role_of(bid: str, tree: str) -> str | None:
    match = re.search(rf"(?m)^\s*\[{re.escape(bid)}\]\s+(\S+)", tree)
    return match.group(1) if match else None


def mismatch(action: str, tree: str) -> str | None:
    """'verb on role' when the verb cannot apply to the target, 'unknown bid', else None."""
    match = _CALL.match(action.strip())
    if not match:
        return None
    verb, bid, arg = match.groups()
    role = role_of(bid, tree)
    if role is None:
        return "unknown bid"  # truncated or mismatched tree, not a verb error
    if (verb in ("fill", "clear") and role not in TEXT_ROLES) or (
            verb == "select_option" and role not in SELECT_ROLES):
        return f"{verb} on {role}"
    if verb == "press" and arg is not None and not _KEY.fullmatch(arg):
        return f"press with text {arg!r}"
    return None


def main(paths: list[str]) -> None:
    stats = defaultdict(lambda: {"actions": 0, "bad": defaultdict(int)})
    for path in paths:
        model = "?"
        with open(path) as f:
            lines = f.readlines()
        for line in lines:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "start":
                model = rec.get("model", "?")
            elif rec.get("type") == "step" and rec.get("action"):
                stats[model]["actions"] += 1
                bad = mismatch(rec["action"], rec.get("tree", ""))
                if bad:
                    stats[model]["bad"][bad] += 1
    for model, s in sorted(stats.items()):
        n_bad = sum(v for k, v in s["bad"].items() if k != "unknown bid")
        kinds = ", ".join(f"{k} x{v}" for k, v in sorted(s["bad"].items(), key=lambda kv: -kv[1]))
        print(f"{model}: {n_bad}/{s['actions']} wrong verb for element ({n_bad / s['actions']:.0%})"
              + (f"  [{kinds}]" if kinds else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
