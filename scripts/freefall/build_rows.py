"""build_rows.py OUT.jsonl CALLS_DIR RESULTS.jsonl...: teacher episodes -> SFT rows for scripts/v2/sft_train.py, one row per good step.
Only split "train", reward 1. The student learns to think, then act:
the teacher's own reasoning (cleaned, see thought()) in <think> tags, then the command lines. Prints why steps are dropped."""

import collections
import json
import pathlib
import re
import sys
from tasks import T, TRAIN

SPLIT = {k["id"]: (k["split"], k["app"], k["goal"]) for k in T}
LINE = re.compile(
    r'^(?:(?:click|double|move) \d+ \d+(?: (?:left|right|middle))?(?: x\d)?|drag \d+ \d+ \d+ \d+|scroll \d+ \d+ -?\d+ -?\d+|(?:press|focus) #\d+|type #\d+ ".*"|type ".*"|press [\w+=\-,./]+|wait \d+|inspect \d+ \d+ \d+ \d+|done ".*")$'
)
LOOK = re.compile(r"^(inspect|wait)\b")
ZOOM = re.compile(r"Use image N for screen|Use image \d+ for screen")


def parts(req):
    c = req["messages"][-1]["content"]
    return [p for p in c if p["type"] != "text"], "\n".join(
        p["text"] for p in c if p["type"] == "text"
    )


def field(text, name):
    m = re.search(rf"^{name}[^:\n]*: (.*)$", text, re.M)
    return m.group(1) if m else ""


def commands(history):
    return re.split(
        r"; (?=(?:click|double|move|drag|scroll|press|focus|type|wait|inspect|done|open|say|note)\b)",
        history,
    )


def clean(text):
    """Remove traces of dropped looks: zoom notes in the feedback, inspect and wait in the list of done commands."""
    out = []
    for line in text.split("\n"):
        if line.startswith("Feedback: "):
            f = [x for x in line[10:].split(" | ") if not ZOOM.search(x)]
            line = "Feedback: " + " | ".join(f) if f else None
        elif line.startswith("Confirmed commands"):
            h, v = line.split(": ", 1)
            v = [x for x in commands(v) if not LOOK.match(x)]
            line = f"{h}: " + ("; ".join(v) or "none")
        if line is not None:
            out.append(line)
    return "\n".join(out)


DONE = 'done "The task is done."'
DONE_THOUGHT = "The screen shows that the requested change is saved. The task is finished."
FINISHED = re.compile(
    r"already (?:done|complete|set|shows)|task (?:is|seems|appears)(?: already)? (?:complete|done)",
    re.I,
)
MAX_THOUGHT = 1600  # characters, about 400 tokens: longer ones are the teacher going in circles


def thought(call, lines, after=""):
    """The reasoning to learn for this step, or None when there is no usable one.

    The student never sees the zoomed pictures, so sentences about them go. The teacher often skips
    reasoning on easy steps: then one sentence names the element, taken from the confirmed commands."""
    said_done = call["text"].strip().split("\n")[-1].startswith("done")
    if lines == [DONE] and not said_done:
        return DONE_THOUGHT  # the teacher went on after the task was solved: its reasoning is wrong here
    text = re.sub(r"</?think>", "", call.get("reasoning") or "").strip()
    text = " ".join(
        x
        for x in re.split(r"(?<=[.!?:])\s+|\n+", text)
        if x.strip() and not re.search(r"inspect|zoom|crop|image \d|main screenshot", x, re.I)
    )
    if lines != [DONE] and FINISHED.search(text):
        return None  # says the task is finished, but goes on
    if text:
        return text if len(text) <= MAX_THOUGHT else None
    if lines == [DONE]:
        return DONE_THOUGHT
    for x in reversed(commands(field(after, "Confirmed commands"))):
        m = re.match(re.escape(lines[0]) + r' on (\w+ ".+") \(ok\)$', x)
        if m:
            return f"The next step for this task is the {m.group(1)}."
    return None


def episode(calls, solved=None):
    """[(call, reply lines)] worth learning, and why the others are not."""
    good, why, last = [], collections.Counter(), None
    for i, c in enumerate(calls):
        if (
            solved and c["t"] > solved + 1
        ):  # this screen shows the finished task: the right answer is to stop, whatever the teacher said
            good.append((c, [DONE]))
            why["steps after the task was solved"] += len(calls) - i - 1
            break
        if c.get("error") or c.get("status") != 200 or c.get("finish") not in ("stop", None):
            why["call failed or cut"] += 1
            continue
        lines = [line.strip() for line in c["text"].strip().split("\n") if line.strip()]
        if not lines or not all(LINE.match(line) for line in lines):
            why["not a valid command"] += 1
            continue
        if lines[0].startswith("done"):
            good.append((c, [DONE]))
            break
        if all(LOOK.match(line) for line in lines):
            why["only looks or waits"] += 1
            continue
        if i + 1 == len(calls):
            why["result unknown"] += 1
            continue
        after = parts(calls[i + 1]["request"])[1]
        fb = field(after, "Feedback")
        ran = [
            x for x in commands(field(after, "Confirmed commands")) if x.endswith(" (ok)")
        ]  # each entry: command, maybe the element name, (ok) or (error: ...)
        if re.search(r"failed:|rejected|did not run|no valid command|skipped", fb):
            why["command failed"] += 1
            continue
        if "No visible screen change" in fb:
            why["no effect on the screen"] += 1
            continue
        lines = [line for line in lines if not line.startswith("done")]
        while lines and LOOK.match(lines[-1]):
            lines.pop()
        lines = [line for line in lines if not line.startswith("inspect")]
        if not all(any(x.startswith(line + " ") for x in ran) for line in lines):
            why["not all commands confirmed"] += 1
            continue
        if lines == last:
            why["same as the step before"] += 1
            continue
        good.append((c, lines))
        last = lines
    return good, why


if __name__ == "__main__":
    out, calls_dir, results = (
        pathlib.Path(sys.argv[1]),
        pathlib.Path(sys.argv[2]),
        [json.loads(line) for f in sys.argv[3:] for line in open(f)],
    )
    why, rows, apps, eps = collections.Counter(), [], collections.Counter(), 0
    for r in results:
        split, app, goal = SPLIT.get(r["id"], ("?", "?", ""))
        if split != "train" or app not in TRAIN or r["reward"] != 1:
            why[f"episode: {'not training' if split != 'train' else 'not solved'}"] += 1
            continue
        calls = [json.loads(line) for line in open(calls_dir / f"{r['episode']}.jsonl")]
        text = parts(calls[0]["request"])[1]
        if field(text, "Task") != goal:
            why["episode: task text changed since"] += 1
            continue
        if "0-1000 grid" not in text:
            why["episode: pixel coordinates"] += 1
            continue
        good, w = episode(calls, r.get("solved_at"))
        why.update(w)
        eps += 1
        for c, lines in good:
            nxt = calls.index(c) + 1
            think = thought(c, lines, parts(calls[nxt]["request"])[1] if nxt < len(calls) else "")
            if think is None:
                why["no usable reasoning"] += 1
                continue
            im, tx = parts(c["request"])
            u = im[0]["image_url"]["url"].split(",", 1)[1]
            rows.append(
                dict(
                    messages=[
                        dict(role="system", content=c["request"]["messages"][0]["content"]),
                        dict(
                            role="user",
                            content=[
                                dict(type="image", png_b64=u),
                                dict(type="text", text=clean(tx)),
                            ],
                        ),
                        dict(
                            role="assistant",
                            content=f"<think>\n{think}\n</think>\n\n" + "\n".join(lines),
                        ),
                    ],
                    tools=[],
                    task=r["id"],
                    app=app,
                    reward=1,
                    source=r["episode"],
                )
            )
            apps[app] += 1
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    used = {x["app"] for x in rows}
    assert used <= set(TRAIN)
    print(
        f"{eps} episodes, {len(rows)} rows, {len({x['task'] for x in rows})} tasks, done rows {sum(x['messages'][-1]['content'].endswith(DONE) for x in rows)}, {out.stat().st_size >> 20} MB\nper app {dict(apps)}\ndropped {dict(why.most_common())}"
    )
