"""Teacher-proposed live train tasks and a teacher judge for live episodes (InSTA-style pilot).

  propose       seed sites -> start page text + links (plain HTTP) -> teacher proposes K tasks per site
                in the manifests/v2_daytoday_tasks.json schema -> grounded, filtered train manifest
  drop-blocked  remove tasks whose start page daytoday_bench --preflight-sites found blocked
  judge         daytoday_bench records -> teacher yes/no with evidence -> judged.jsonl + agreement

The teacher is any OpenAI-compatible server (tiny_eyes.v2_model_client.ModelClient); the logic
takes a plain ``teacher(prompt) -> reply`` callable so the tests use fakes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlparse

from tiny_eyes.polite import POLITE, UA
from tiny_eyes.v2_daytoday import (KINDS, ROOT, answer_matches, load_manifest, normalize,
                                   validate_manifest)

Teacher = Callable[[str], str]
SITES = ROOT / "manifests" / "v2_live_propose_sites.json"
EXCLUDE_MANIFESTS = (ROOT / "manifests" / "v2_daytoday_tasks.json",
                     ROOT / "manifests" / "v2_live_train_tasks.json")
BANNED = ("wikipedia", "github", "huggingface", "mozilla", "toscrape")

PROPOSE_PROMPT = """You write read-only browsing tasks for a web agent that starts at {start_url} (site {site}).
Below are the text and the links of the start page. Propose {k} tasks as a JSON list; each item is
{{"kind": "navigation" or "answer", "goal": "...", "target_url": "<navigation only: exact URL of the page to open>",
 "answer": "<answer only: short value exactly as written on the page>", "answer_type": "number|text|date|code",
 "source_url": "<answer only: URL on this site where the answer is visible>", "requires_browsing": true or false}}
Rules: about one third navigation, two thirds answer. Every URL is on {site} and reachable by clicking from the
start page (prefer the links below). Answers are short (<= 60 characters) and stable: no live counters, prices,
today's date or news. Set requires_browsing to false when a person could answer without opening the site
(general knowledge). The goal says what to find, never the URL. No logins, no forms that write, no downloads.
Reply with the JSON list only.

START PAGE TEXT:
{text}

LINKS:
{links}"""

CLOSED_BOOK_PROMPT = """Answer from memory, without browsing, with the short value only. If you cannot know it
without opening the website, reply UNKNOWN.
Question: {goal}"""

JUDGE_PROMPT = """A web agent was given this task: {goal}
Task kind: {kind}. Agent's final answer: {answer}. Final URL: {final_url}. Final page title: {title}.
Pages the agent saw (the ones containing the answer, then the last page):
{obs}

Was the task really completed? For an answer task the final answer must be correct according to the
observation; for a navigation task the final page must be the requested page. Reply with JSON only:
{{"evidence": "<short quote from the observation or URL>", "completed": true or false}}"""


# --- sites and page text -----------------------------------------------------------------------

def base_domain(host: str) -> str:
    labels = host.lower().removeprefix("www.").split(".")
    two_level = len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in {"co", "com", "org", "net", "gov", "ac", "edu"}
    return ".".join(labels[-3:] if two_level else labels[-2:])


def excluded_domains(paths=EXCLUDE_MANIFESTS) -> set[str]:
    """Registered domains of every dev/test and existing train site."""
    out = set()
    for path in paths:
        for task in load_manifest(path)["tasks"]:
            out.add(base_domain(task["site"]))
            out.add(base_domain(urlparse(task["start_url"]).hostname or ""))
    return out


def site_allowed(url: str, excluded: set[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return bool(host) and base_domain(host) not in excluded and not any(b in host for b in BANNED)


class _PageText(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "template"}

    def __init__(self, base: str):
        super().__init__()
        self.base, self.depth, self.parts, self.links, self._href, self._text = base, 0, [], [], None, []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        elif tag == "a":
            self._href, self._text = dict(attrs).get("href"), []

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1
        elif tag == "a" and self._href:
            url = urljoin(self.base, self._href).split("#")[0]
            if _web_url(url):
                self.links.append((" ".join("".join(self._text).split())[:60], url))
            self._href = None

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data)
            if self._href:
                self._text.append(data)


class _PoliteRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        POLITE.wait(newurl)  # robots + interval before each hop is followed
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_PoliteRedirect)


def fetch_page(url: str, timeout: float = 10) -> tuple[str, str, list[tuple[str, str]]]:
    """(final URL, readable text, [(link text, absolute URL)]) of one page, plain HTTP."""
    POLITE.wait(url)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with _OPENER.open(req, timeout=timeout) as resp:
        final = resp.geturl()
        html = resp.read(3_000_000).decode(resp.headers.get_content_charset() or "utf-8", "replace")
    parser = _PageText(final)
    parser.feed(html)
    return final, " ".join(" ".join(parser.parts).split()), parser.links


# --- proposals ---------------------------------------------------------------------------------

def parse_json(reply: str) -> Any:
    """Last top-level JSON list/object in a reply (thinking block and code fences ignored); None if none.
    Last, not first: a teacher that thinks in plain text (Qwen3.6 with thinking off) drafts JSON before
    its final answer."""
    reply = reply.split("</think>")[-1]
    found, i = None, 0
    while i < len(reply):
        if reply[i] in "[{":
            try:
                found, end = json.JSONDecoder().raw_decode(reply[i:])
                i += end
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return found


def _web_url(url: Any) -> bool:
    """https anywhere, or plain http only on http://localhost:PORT (self-hosted envs); no userinfo tricks."""
    if not isinstance(url, str):
        return False
    p = urlparse(url)
    if p.username is not None or p.password is not None:
        return False
    try:
        port = p.port
    except ValueError:
        return False
    return p.scheme == "https" or (p.scheme == "http" and p.hostname == "localhost" and port is not None)


def _host(url: str) -> str:
    """Site key: hostname, or localhost:PORT for self-hosted sites (shopping and reddit differ by port)."""
    p = urlparse(url)
    return p.netloc.lower() if p.hostname == "localhost" else (p.hostname or "").lower()


def _same_site(url: Any, host: str) -> bool:
    """https on the same host; self-hosted seeds: plain http on the same localhost:PORT."""
    if not _web_url(url):
        return False
    return _host(url).removeprefix("www.") == host.removeprefix("www.")


def _norm(url: str) -> str:
    return url.split("#")[0].rstrip("/")


def build_task(seed: dict, prop: Any, *, fetch: Callable | None = fetch_page, reachable: set[str] | None = None,
               teacher: Teacher | None = None) -> tuple[dict | None, str]:
    """One proposal -> (task without id, "ok") or (None, reason). Network only via fetch/teacher.
    reachable: normalized URLs linked from the start page or a page it links to (None = no check)."""
    if not isinstance(prop, dict):
        return None, "not an object"
    kind, goal = prop.get("kind"), prop.get("goal")
    host = _host(seed["start_url"])
    if kind not in KINDS or not isinstance(goal, str) or not 10 <= len(goal) <= 300:
        return None, "bad kind or goal"
    if prop.get("requires_browsing") is not True:
        return None, "general knowledge (requires_browsing not true)"
    task = {"split": "train", "site": seed["site"], "start_url": seed["start_url"], "kind": kind,
            "goal": goal.strip()}
    if kind == "navigation":
        target = prop.get("target_url")
        if not _same_site(target, host):
            return None, "target_url not on the site"
        target = _norm(target)
        if target in (seed["start_url"].rstrip("/"), _norm(urljoin(seed["start_url"], "/"))):
            return None, "target is the start page"
        if reachable is not None and target not in reachable:
            return None, "target not linked within 2 clicks of the start page"
        try:
            final = fetch(target)[0] if fetch else target
        except Exception as exc:
            return None, f"target does not load ({type(exc).__name__})"
        if not _same_site(final, host):
            return None, "target redirects off the site"
        final = _norm(final)  # where the agent lands; exact page, optional slash/query/fragment
        task.update(answer_type="navigation",
                    check={"type": "url", "pattern": "^" + re.escape(final) + r"/?(?:[?#]|$)"},
                    source_url=final)
    else:
        answer, source = prop.get("answer"), prop.get("source_url")
        if not isinstance(answer, str) or not 1 <= len(answer.strip()) <= 60:
            return None, "missing or long answer"
        if not _same_site(source, host):
            return None, "source_url not on the site"
        check = {"type": "normalized", "expected": answer.strip()}
        if fetch:
            try:
                final, text, _ = fetch(source)
                if not _same_site(final, host):
                    return None, "source_url redirects off the site"
                if normalize(answer) not in normalize(text):
                    return None, "answer not visible on source_url"
            except Exception as exc:
                return None, f"source_url does not load ({type(exc).__name__})"
        if teacher and answer_matches(check, teacher(CLOSED_BOOK_PROMPT.format(goal=goal)).strip()):
            return None, "general knowledge (teacher answers without browsing)"
        task.update(answer_type=str(prop.get("answer_type") or "text"), check=check, source_url=source)
    task["verified_by"] = f"proposer {date.today()}: " + (
        "target fetched" if kind == "navigation" else "answer found in source_url text")
    return task, "ok"


def propose_site(seed: dict, teacher: Teacher, *, k: int = 5, excluded: set[str],
                 fetch=fetch_page, closed_book: bool = True) -> tuple[list[dict], list[str]]:
    if not site_allowed(seed["start_url"], excluded):
        return [], [f"{seed['site']}: excluded (dev/test/train domain or banned family)"]
    if not _web_url(seed["start_url"]):
        return [], [f"{seed['site']}: start_url must be https or http://localhost:PORT"]
    try:
        final, text, links = fetch(seed["start_url"])
    except Exception as exc:
        return [], [f"{seed['site']}: start page failed ({type(exc).__name__})"]
    host = _host(seed["start_url"])
    if not _same_site(final, host):
        return [], [f"{seed['site']}: start page redirects off the site ({final})"]
    hop1 = {_norm(u) for _, u in links if _same_site(u, host)}
    pages: dict[str, tuple] = {}

    def cached(url):  # one fetch per URL; pages linked from the start page widen `reachable`
        if url not in pages:
            pages[url] = fetch(url)
        return pages[url]
    links = list(dict.fromkeys(f"{t} -> {u}" for t, u in links if t and _same_site(u, host)))[:150]
    k = seed.get("k", k)  # self-hosted seeds ask for more tasks than live ones
    props: list = []
    while len(props) < k:  # calls of <= 8 tasks keep each reply well inside max_tokens
        n = min(8, k - len(props))
        avoid = "".join(f"\n- {p.get('goal')}" for p in props if isinstance(p, dict))
        reply = teacher(PROPOSE_PROMPT.format(start_url=seed["start_url"], site=seed["site"], k=n,
                                              text=text[:8000], links="\n".join(links))
                        + (f"\n\nDo not repeat these goals:{avoid}" if avoid else ""))
        batch = parse_json(reply)
        if not isinstance(batch, list) or not batch:
            break
        props += batch[:n]
        if len(batch) < n:  # the teacher has no more ideas
            break
    if not props:
        return [], [f"{seed['site']}: reply is not a JSON list"]
    tasks, notes = [], []
    # answer proposals first: the pages they fetch can make navigation targets reachable
    props = sorted(props, key=lambda p: isinstance(p, dict) and p.get("kind") == "navigation")
    for prop in props:
        reachable = hop1 | {_norm(u) for url, page in pages.items() if _norm(url) in hop1 for _, u in page[2]}
        task, why = build_task(seed, prop, fetch=cached, reachable=reachable,
                               teacher=teacher if closed_book else None)
        if task:
            tasks.append(task)
        else:
            notes.append(f"{seed['site']}: dropped ({why}): {str(prop)[:120]}")
    return tasks, notes


def make_manifest(tasks: list[dict], teacher_name: str) -> dict:
    seen, kept = set(), []
    for task in tasks:
        key = (task["site"], normalize(task["goal"]))
        if key not in seen:
            seen.add(key)
            kept.append({"id": f"gen{len(kept) + 1:03d}", **task})
    return {"name": "v2_live_gen_tasks", "created": str(date.today()), "split": "train",
            "purpose": "Teacher-proposed live TRAIN tasks (tiny_eyes.v2_propose); same schema and checkers "
                       "as manifests/v2_daytoday_tasks.json.",
            "generator": teacher_name, "sites": sorted({t["site"] for t in kept}), "tasks": kept}


# --- judge -------------------------------------------------------------------------------------

def _observations(record: dict) -> list[str]:
    """Read each decision's current observation before later prompts compress it."""
    chats = record.get("decision_chats")
    if chats:
        messages = (next((m for m in reversed(d["messages"]) if m.get("role") in ("user", "tool")), None)
                    for d in chats)
    else:
        messages = record.get("messages") or []  # legacy recordings
    out = []
    initial_prompt = False
    for msg in messages:
        if not msg or msg.get("role") not in ("user", "tool"):
            continue
        content = msg["content"]
        if not isinstance(content, str):
            content = "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
        if content.startswith(("[earlier page omitted:", "[previous observation omitted]")):
            continue  # history summaries can quote the model's own answer
        # The goal can quote the answer, even in a tool message on a later page.
        _, marker, tree = content.partition("\nAccessibility tree:\n")
        if marker:
            content = tree.partition("\nPrevious action error: ")[0].removesuffix(
                "\nReply with exactly one permitted call.")
        elif not out and msg["role"] == "user":
            initial_prompt = True  # legacy prompt with no reliable boundary between goal and page
        out.append(content)
    return out[1:] if initial_prompt and len(out) > 1 else out


def last_observation(record: dict, limit: int = 6000) -> str:
    """Text of the last observation of a --record-messages record; "" without messages."""
    obs = _observations(record)
    return obs[-1][-limit:] if obs else ""


def judge_evidence(record: dict, needles: list[str], limit: int = 9000) -> str:
    """Up to 2 earlier pages that contain the answer (a window around the match), then the last page.
    The judge used to see only the start page; each part is capped so the last page never pushes the
    answer pages out."""
    obs = _observations(record)
    if not obs:
        return ""
    keys = [normalize(n) for n in needles if n and len(normalize(n)) >= 3]
    def find(o: str) -> int:  # raw offset of the first answer match; whitespace runs may differ
        hits = [m.start() for k in keys
                if (m := re.search(r"\s+".join(map(re.escape, k.split())), o, re.IGNORECASE))]
        return min(hits, default=-1)

    def window(o: str) -> str | None:
        pos = find(o)
        return o[max(0, pos - 900):pos + 900] if pos >= 0 else None

    parts = ["[page with the answer]\n" + w for w in map(window, obs[:-1]) if w][-2:]
    last, tail = obs[-1], limit - 4000
    pos = find(last)
    if 0 <= pos < len(last) - tail:  # the answer is above the tail: show it, and a shorter tail
        tail = limit - 6000
        parts.append("[last page, around the answer]\n" + last[max(0, pos - 900):pos + 900])
    parts.append("[last page, end]\n" + last[-tail:])
    return "\n\n".join(parts)


def loose_match(task: dict, answer: str | None) -> bool:
    """Train-data only (the frozen bench keeps answer_matches): the answer contains the expected string
    as whole words and is at most 3x longer (a full address for a street); numbers must match exactly."""
    expected = task.get("check", {}).get("expected")
    if task.get("kind") != "answer" or not expected or not answer:
        return False
    a, e = normalize(answer), normalize(expected)
    if len(e) < 5 or len(a) > 3 * len(e) or re.fullmatch(r"[\d.,\s%$-]+", e):
        return False
    negations = {"not", "no", "none", "never", "isn't", "aren't", "doesn't", "don't"}
    if negations & set(a.split()) - set(e.split()):  # "not available" for "available"
        return False
    return re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", a) is not None


def judge_prompt(task: dict, record: dict) -> str:
    return JUDGE_PROMPT.format(goal=task["goal"], kind=task["kind"], answer=record.get("answer"),
                               final_url=record.get("final_url"), title=record.get("final_title"),
                               obs=judge_evidence(record, [record.get("answer"),
                                                           task.get("check", {}).get("expected")])
                               or "(not recorded)")


def parse_verdict(reply: str) -> tuple[bool | None, str]:
    data = parse_json(reply)
    if isinstance(data, dict) and isinstance(data.get("completed"), bool):
        return data["completed"], str(data.get("evidence", ""))[:300]
    return None, ""


def judge_record(task: dict, record: dict, teacher: Teacher) -> dict:
    verdict, evidence = parse_verdict(teacher(judge_prompt(task, record)))
    checker = bool(record["success"]) or loose_match(task, record.get("answer"))
    return {"task_id": record["task_id"], "run": record.get("run"), "site": record["site"],
            "kind": record["kind"], "checker": checker, "strict_checker": record["success"], "judge": verdict,
            "evidence": evidence, "agree": None if verdict is None else verdict == checker}


def judgeable(records: list[dict], tasks: dict) -> tuple[list[dict], dict]:
    """Records the judge can score; skips (with a warning) unknown task ids and records without messages."""
    keep, missing, no_msgs = [], 0, 0
    for r in records:
        if r.get("task_id") not in tasks:
            missing += 1
        elif not r.get("messages"):
            no_msgs += 1
        else:
            keep.append(r)
    if missing or no_msgs:
        print(f"judge: skipped {missing} records with a task id not in the manifest, "
              f"{no_msgs} without recorded messages (run with --record-messages)", file=sys.stderr)
    return keep, {"missing_task": missing, "no_messages": no_msgs}


def summarize(rows: list[dict]) -> dict:
    judged = [r for r in rows if r["agree"] is not None]
    verified = [r for r in rows if r["checker"] and r["judge"]]
    return {"episodes": len(rows), "judged": len(judged),
            "agreement": round(sum(r["agree"] for r in judged) / len(judged), 3) if judged else None,
            "verified_successes": len(verified), "verified_sites": len({r["site"] for r in verified})}


# --- CLI ---------------------------------------------------------------------------------------

TEACHER_MAX_LEN = 16384


def _teacher(url: str, max_tokens: int) -> tuple[Teacher, str]:
    from tiny_eyes.v2_model_client import ModelClient, api_key_from_env

    client = ModelClient(url, api_key=api_key_from_env())
    # prompt + reply must fit the teacher's context (runbook deploy: PILOT_VLLM_MAX_LEN=16384);
    # chars/3 over-estimates tokens, so long link-heavy pages get a smaller reply budget, never a 400
    return (lambda prompt: client.chat([{"role": "user", "content": prompt}],
                                       max_tokens=max(1024, min(max_tokens, TEACHER_MAX_LEN - len(prompt) // 3 - 256)),
                                       temperature=0.0, top_p=1.0, enable_thinking=False).choices[0].text,
            client.served_model())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--teacher-url", required=True)
    p.add_argument("--sites", default=str(SITES))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--out", required=True)
    p.add_argument("--no-closed-book", action="store_true", help="skip the answer-from-memory probe")
    d = sub.add_parser("drop-blocked")
    d.add_argument("manifest")
    d.add_argument("preflight", help="daytoday_bench --preflight-sites jsonl")
    j = sub.add_parser("judge")
    j.add_argument("--teacher-url", required=True)
    j.add_argument("--manifest", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("records", nargs="+", help="daytoday_bench jsonl files")
    args = ap.parse_args(argv)

    if args.cmd == "propose":
        teacher, name = _teacher(args.teacher_url, 11000)
        excluded = excluded_domains()
        seeds = json.loads(Path(args.sites).read_text())["sites"]
        with ThreadPoolExecutor(8) as pool:
            def one(s):  # one site's teacher/HTTP failure must not lose the others
                try:
                    return propose_site(s, teacher, k=args.k, excluded=excluded,
                                        closed_book=not args.no_closed_book)
                except Exception as exc:
                    return [], [f"{s['site']}: failed ({type(exc).__name__}: {exc})"[:300]]
            results = list(pool.map(one, seeds))
        for note in (n for _, notes in results for n in notes):
            print(note, file=sys.stderr)
        manifest = make_manifest([t for tasks, _ in results for t in tasks], name)
        problems = validate_manifest(manifest)
        Path(args.out).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        print(f"{len(manifest['tasks'])} tasks on {len(manifest['sites'])} sites -> {args.out}"
              + (f"; INVALID: {problems}" if problems else ""))
        sys.exit(1 if problems else 0)
    elif args.cmd == "drop-blocked":
        rows = [json.loads(line) for line in Path(args.preflight).read_text().splitlines() if line]
        bad = {r["start_url"] for r in rows if r.get("blocked") or r.get("error")}
        manifest = load_manifest(args.manifest)
        manifest["tasks"] = [t for t in manifest["tasks"] if t["start_url"] not in bad]
        manifest["sites"] = sorted({t["site"] for t in manifest["tasks"]})
        Path(args.manifest).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        print(f"dropped start pages {sorted(bad)}; {len(manifest['tasks'])} tasks left; "
              f"problems: {validate_manifest(manifest)}")
    else:
        teacher, _ = _teacher(args.teacher_url, 6000)
        tasks = {t["id"]: t for t in load_manifest(args.manifest)["tasks"]}
        records = [json.loads(line) for f in args.records for line in Path(f).read_text().splitlines() if line]
        records, skipped = judgeable(records, tasks)
        with ThreadPoolExecutor(16) as pool:
            def one(r):  # a teacher error leaves this record unjudged instead of aborting the run
                try:
                    return judge_record(tasks[r["task_id"]], r, teacher)
                except Exception as exc:
                    return {"task_id": r["task_id"], "run": r.get("run"), "site": r["site"], "kind": r["kind"],
                            "checker": bool(r["success"]) or loose_match(tasks[r["task_id"]], r.get("answer")),
                            "strict_checker": r["success"], "judge": None,
                            "evidence": f"error: {type(exc).__name__}", "agree": None}
            rows = list(pool.map(one, records))
        Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(json.dumps({**summarize(rows), **skipped}))


if __name__ == "__main__":
    main()
