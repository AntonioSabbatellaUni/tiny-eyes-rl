"""Task proposer and judge with fake teacher replies: no network, no model."""
import json

from tiny_eyes.v2_daytoday import url_matches, validate_manifest
from tiny_eyes.v2_propose import (base_domain, excluded_domains, judgeable, judge_record, make_manifest, parse_verdict,
                                  propose_site, summarize)

SEED = {"site": "www.example-tables.org", "start_url": "https://www.example-tables.org/"}
PAGES = {"https://www.example-tables.org/steel": "Steel density 7850 kg/m3 at 20 C",
         "https://www.example-tables.org/units/psi": "Pressure units: PSI",
         "https://www.example-tables.org/units/kpa": "Kilopascal"}


REDIRECT = {"https://www.example-tables.org/moved": "https://other.com/x"}


def fake_fetch(url):
    if url == SEED["start_url"]:
        return url, "Start page with tables", [("Steel", "https://www.example-tables.org/steel"),
                                               ("Units", "https://www.example-tables.org/units"),
                                               ("PSI", "https://www.example-tables.org/units/psi")]
    if url in REDIRECT:
        return REDIRECT[url], "Steel density 7850 kg/m3", []
    if url == "https://www.example-tables.org/units":
        return url, "Units: bar and kPa", [("kPa", "https://www.example-tables.org/units/kpa")]
    if url not in PAGES:
        raise OSError("404")
    return url, PAGES[url], []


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
                        fetch=fake_fetch)


def test_good_proposals_become_valid_train_tasks():
    reply = "<think>plan</think>```json\n" + json.dumps(GOOD + BAD) + "\n```"
    tasks, notes = propose(SEED, reply)
    assert [t["kind"] for t in tasks] == ["answer", "navigation"]
    ans, nav = tasks
    assert url_matches(nav["check"], "https://www.example-tables.org/units/psi?x=1")
    assert not url_matches(nav["check"], "https://evil.com/?https://www.example-tables.org/units/psi")
    assert url_matches(nav["check"], "https://www.example-tables.org/units/psi/")
    assert not url_matches(nav["check"], "https://www.example-tables.org/units/psileft")
    assert not url_matches(nav["check"], "https://www.example-tables.org/units/psi/other")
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


def test_redirects_and_reachability():
    props = [
        {"kind": "answer", "goal": "Find the density of steel on the moved page.", "answer": "7850 kg/m3",
         "source_url": "https://www.example-tables.org/moved", "requires_browsing": True},
        {"kind": "navigation", "goal": "Open the page about steel grades in detail.",
         "target_url": "https://www.example-tables.org/steel/grades", "requires_browsing": True},
    ]
    tasks, notes = propose(SEED, json.dumps(props))
    assert tasks == [] and "redirects off the site" in notes[0] and "not linked" in notes[1]
    # kPa is linked only from /units: reachable once an answer task has fetched /units
    kpa = {"kind": "navigation", "goal": "Open the page about kilopascal units.",
           "target_url": "https://www.example-tables.org/units/kpa", "requires_browsing": True}
    units = {"kind": "answer", "goal": "Find which pressure units the units page lists.", "answer": "bar",
             "source_url": "https://www.example-tables.org/units", "requires_browsing": True}
    assert propose(SEED, json.dumps([kpa]))[0] == []
    assert [t["kind"] for t in propose(SEED, json.dumps([kpa, units]))[0]] == ["answer", "navigation"]


def test_base_domain_two_level_suffixes():
    assert base_domain("www.nhs.uk") == "nhs.uk"
    assert base_domain("www.bbc.co.uk") == "bbc.co.uk" and base_domain("news.bbc.co.uk") == "bbc.co.uk"
    assert base_domain("www.abc.net.au") == "abc.net.au" and base_domain("docs.python.org") == "python.org"


def test_judge_skips_unknown_and_unrecorded():
    tasks = {"gen001": {}}
    keep, skipped = judgeable([{"task_id": "gen001", "messages": [1]}, {"task_id": "nope", "messages": [1]},
                               {"task_id": "gen001", "messages": None}], tasks)
    assert len(keep) == 1 and skipped == {"missing_task": 1, "no_messages": 1}


def test_navigation_pattern_uses_the_landing_page_after_a_same_site_redirect():
    def fetch(url):
        if url == "https://www.example-tables.org/units/psi":
            return "https://www.example-tables.org/units/psi/index.html", "PSI", []
        return fake_fetch(url)
    nav = dict(GOOD[0], target_url="https://www.example-tables.org/units/psi")
    tasks, _ = propose_site(SEED, teacher_replying(json.dumps([nav])), k=10, excluded=excluded_domains(), fetch=fetch)
    assert url_matches(tasks[0]["check"], "https://www.example-tables.org/units/psi/index.html")


def test_same_site_localhost_compares_port():
    from tiny_eyes.v2_propose import _host, _same_site
    shop = _host("http://localhost:7770/")
    assert shop == "localhost:7770"
    assert _same_site("http://localhost:7770/electronics.html", shop)
    assert not _same_site("http://localhost:9999/forums", shop)
    assert not _same_site("http://example.org/", "example.org")  # live sites stay https-only


def test_selfhosted_train_manifest_validates_frozen_http_fails():
    task = {"id": "gen001", "split": "train", "site": "wa-shopping", "start_url": "http://localhost:7770/",
            "kind": "navigation", "goal": "Open the electronics category.", "answer_type": "navigation",
            "check": {"type": "url", "pattern": "^http://localhost:7770/electronics"}}
    assert validate_manifest({"split": "train", "tasks": [task]}) == []
    frozen = [{**task, "id": f"t{i}", "split": "dev" if i < 20 else "test", "site": f"s{i}"} for i in range(30)]
    assert any("must be https" in e for e in validate_manifest({"tasks": frozen}))


def test_http_only_for_localhost_and_no_userinfo_bypass():
    from tiny_eyes.v2_propose import _same_site
    assert _same_site("http://localhost:7770/x", "localhost:7770")
    assert not _same_site("http://localhost:9999/x", "localhost:7770")
    assert not _same_site("http://localhost:1@example.org/x", "example.org")
    assert not _same_site("http://example.org/x", "example.org")
    assert _same_site("https://www.example.org/x", "example.org")


def test_propose_batches_of_eight_and_stops_when_the_teacher_runs_dry():
    calls = []
    def teacher(prompt):
        if prompt.startswith("Answer from memory"):
            return "UNKNOWN"
        calls.append(prompt)
        n = 8 if len(calls) == 1 else 3  # second reply is short: no more ideas
        return json.dumps([dict(GOOD[1], goal=f"Find the density of steel listed on the site, variant {len(calls)}-{i}.")
                           for i in range(n)])
    tasks, _ = propose_site(dict(SEED, k=20), teacher, excluded=excluded_domains(), fetch=fake_fetch)
    assert len(calls) == 2 and "Do not repeat these goals" in calls[1]
    assert len(tasks) == 11


def test_train_manifest_rejects_localhost_userinfo_trick():
    from tiny_eyes.v2_daytoday import validate_manifest
    task = {"id": "a", "split": "train", "site": "x", "kind": "navigation", "goal": "Open the page about something.",
            "answer_type": "navigation", "check": {"type": "url", "pattern": "^http://localhost:7770/a"}}
    ok = {"split": "train", "tasks": [dict(task, start_url="http://localhost:7770/")]}
    bad = {"split": "train", "tasks": [dict(task, start_url="http://localhost:7770@evil.example/")]}
    assert not [e for e in validate_manifest(ok) if "start_url" in e]
    assert [e for e in validate_manifest(bad) if "start_url" in e]


def test_parse_json_takes_the_final_answer_after_plain_text_thinking():
    from tiny_eyes.v2_propose import parse_json
    reply = 'Here is a thinking process:\n- draft {"kind": "answer"} looks ok\n[1, 2]\nFinal:\n```json\n[{"kind": "navigation"}]\n```'
    assert parse_json(reply) == [{"kind": "navigation"}]
    assert parse_json('x {"a": [1, 2]} y') == {"a": [1, 2]}


def test_judge_sees_tool_observations_with_the_answer_and_loose_match():
    task = {"id": "gen002", "goal": "Find the court's street address.", "kind": "answer",
            "check": {"type": "normalized", "expected": "1 First Street, NE"}}
    record = {"task_id": "gen002", "site": "a.org", "kind": "answer", "success": False,
              "answer": "1 First Street, NE, Washington, DC 20543", "final_url": "https://a.org/x", "final_title": "X",
              "messages": [{"role": "user", "content": "Start page"},
                           {"role": "assistant", "content": "click"},
                           {"role": "tool", "content": "Visit us at 1 First Street, NE, Washington, DC 20543"},
                           {"role": "assistant", "content": "back"},
                           {"role": "tool", "content": "x" * 20000 + " Home page again"}]}
    prompts = []
    row = judge_record(task, record, lambda p: prompts.append(p) or '{"evidence": "1 First Street", "completed": true}')
    assert "[page with the answer]" in prompts[0] and "Home page again" in prompts[0]
    assert row["checker"] is True and row["strict_checker"] is False and row["agree"] is True


def test_loose_match_rejects_near_misses():
    from tiny_eyes.v2_propose import loose_match
    def t(e):
        return {"kind": "answer", "check": {"type": "normalized", "expected": e}}
    assert loose_match(t("1 First Street, NE"), "1 First Street, NE, Washington, DC")
    assert not loose_match(t("100"), "1,100 people")
    assert not loose_match(t("Paris"), "Not Paris, it is Lyon in the south of France")
    assert not loose_match(t("New"), "New York")
    assert not loose_match(t("Lyon"), "Lyonnais")
    assert not loose_match(t("available"), "not available")
    assert not loose_match(t("cat food"), "concatenate food")


def test_judge_evidence_centres_on_an_answer_early_in_a_long_last_page():
    from tiny_eyes.v2_propose import judge_evidence
    page = "Header. Rating: 75% of 100. " + "filler text " * 2000 + " Footer links"
    ev = judge_evidence({"messages": [{"role": "user", "content": page}]}, ["75% of 100"])
    assert "[last page, around the answer]" in ev and "75% of 100" in ev and "Footer links" in ev


def test_judge_evidence_finds_the_answer_after_heavy_indentation():
    from tiny_eyes.v2_propose import judge_evidence
    page = "Header\n" + "\n      \n" * 3000 + "Rating:   75%\n   of 100\n" + "x " * 4000 + "end"
    ev = judge_evidence({"messages": [{"role": "user", "content": page}]}, ["75% of 100"])
    assert "Rating:   75%" in ev and ev.count("[last page") == 2
    short = "Rating: 75% of 100 end"
    assert judge_evidence({"messages": [{"role": "user", "content": short}]}, ["75% of 100"]).count("[last page") == 1


def test_judge_evidence_stays_under_the_limit():
    from tiny_eyes.v2_propose import judge_evidence
    page = "x " * 3000 + " 75% of 100 " + "y " * 6000
    msgs = [{"role": "user", "content": "start"}] + [{"role": "tool", "content": page} for _ in range(4)]
    assert len(judge_evidence({"messages": msgs}, ["75% of 100"])) <= 9000
