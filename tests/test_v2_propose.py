"""Task proposer and judge with fake teacher replies: no network, no model."""
import json

from tiny_eyes.v2_daytoday import url_matches, validate_manifest
from tiny_eyes.v2_propose import (excluded_domains, judge_record, make_manifest, parse_verdict,
                                  propose_site, summarize)

SEED = {"site": "www.example-tables.org", "start_url": "https://www.example-tables.org/"}
PAGES = {"https://www.example-tables.org/steel": "Steel density 7850 kg/m3 at 20 C",
         "https://www.example-tables.org/units/psi": "Pressure units: PSI"}


def fake_fetch(url):
    return url, "Start page with tables", [("Steel", "https://www.example-tables.org/steel")]


def fake_text(url):
    if url not in PAGES:
        raise OSError("404")
    return PAGES[url]


GOOD = [
    {"kind": "navigation", "goal": "Open the page about pressure in PSI units.",
     "target_url": "https://www.example-tables.org/units/psi/", "requires_browsing": True},
    {"kind": "answer", "goal": "Find the density of steel listed on the site.", "answer": "7850 kg/m3",
     "answer_type": "number", "source_url": "https://www.example-tables.org/steel", "requires_browsing": True},
]
BAD = [
    {"kind": "answer", "goal": "What is the capital of France?", "answer": "Paris",
     "source_url": "https://www.example-tables.org/steel", "requires_browsing": False},
    {"kind": "answer", "goal": "Find the boiling point of water listed here.", "answer": "100",
     "source_url": "https://www.example-tables.org/steel", "requires_browsing": True},  # not on page
    {"kind": "navigation", "goal": "Open the Flask repository on GitHub.",
     "target_url": "https://github.com/pallets/flask", "requires_browsing": True},  # off site
    {"kind": "click", "goal": "x"},
    "not an object",
]


def teacher_replying(reply, closed_book="UNKNOWN"):
    return lambda prompt: closed_book if prompt.startswith("Answer from memory") else reply


def propose(seed, reply, **kw):
    return propose_site(seed, teacher_replying(reply, **kw), k=10, excluded=excluded_domains(),
                        fetch=fake_fetch, fetch_text=fake_text)


def test_good_proposals_become_valid_train_tasks():
    reply = "<think>plan</think>```json\n" + json.dumps(GOOD + BAD) + "\n```"
    tasks, notes = propose(SEED, reply)
    assert [t["kind"] for t in tasks] == ["navigation", "answer"]
    nav, ans = tasks
    assert url_matches(nav["check"], "https://www.example-tables.org/units/psi?x=1")
    assert not url_matches(nav["check"], "https://evil.com/?https://www.example-tables.org/units/psi")
    assert ans["check"] == {"type": "normalized", "expected": "7850 kg/m3"}
    reasons = " ".join(notes)
    for why in ("general knowledge", "not visible", "not on the site", "bad kind"):
        assert why in reasons
    # 10 distinct sites make a manifest that the bench accepts
    many = [dict(t, site=f"s{i}.org") for i in range(10) for t in tasks]
    manifest = make_manifest(many, "fake")
    assert validate_manifest(manifest) == []
    assert manifest["tasks"][0]["id"] == "gen001" and manifest["split"] == "train"


def test_closed_book_answer_is_rejected():
    tasks, notes = propose(SEED, json.dumps(GOOD), closed_book="7850 kg/m3")
    assert [t["kind"] for t in tasks] == ["navigation"]
    assert "teacher answers without browsing" in notes[0]


def test_dev_test_and_banned_sites_are_rejected():
    for seed in ({"site": "docs.python.org", "start_url": "https://docs.python.org/3/"},
                 {"site": "fr.wikipedia.org", "start_url": "https://fr.wikipedia.org/"},
                 {"site": "www.oeis.org", "start_url": "https://www.oeis.org/"}):  # train site
        tasks, notes = propose(seed, json.dumps(GOOD))
        assert tasks == [] and "excluded" in notes[0]


def test_malformed_reply_is_dropped():
    tasks, notes = propose(SEED, "Sure! Here are some tasks: none")
    assert tasks == [] and "not a JSON list" in notes[0]


def test_judge_prompt_parse_and_agreement():
    task = {"id": "gen001", "goal": "Find the density of steel.", "kind": "answer"}
    record = {"task_id": "gen001", "site": "a.org", "kind": "answer", "success": True, "answer": "7850",
              "final_url": "https://a.org/steel", "final_title": "Steel",
              "messages": [{"role": "user", "content": [{"type": "text", "text": "Steel density 7850"},
                                                        {"type": "image", "png_b64": "x"}]},
                           {"role": "assistant", "content": "done"}]}
    prompts = []

    def teacher(prompt):
        prompts.append(prompt)
        return '{"evidence": "Steel density 7850", "completed": true}'

    row = judge_record(task, record, teacher)
    assert "Steel density 7850" in prompts[0] and "Find the density of steel." in prompts[0]
    assert row["judge"] is True and row["agree"] is True and row["evidence"] == "Steel density 7850"
    assert parse_verdict("yes it did") == (None, "")
    assert parse_verdict('```json\n{"evidence": "", "completed": false}\n```') == (False, "")
    no = judge_record(task, dict(record, messages=None), lambda p: '{"completed": false}')
    unparsed = judge_record(task, record, lambda p: "maybe")
    assert summarize([row, no, unparsed]) == {"episodes": 3, "judged": 2, "agreement": 0.5,
                                              "verified_successes": 1, "verified_sites": 1}
