"""Deterministic AXTree compressor (tiny_eyes.v2_obs): budget, stages, bids, retrieval, history."""
from __future__ import annotations

import copy
import re

import pytest

from tiny_eyes import v2_obs
from tiny_eyes.v2_obs import (ObsIndex, cap_history, compress_observation, fallback_counter,
                              history_summary, model_counter, parse_lines, resolve_history,
                              tree_bids)
from tiny_eyes.v2_policy import parse_observation_call, parse_reply


def chars4(text: str) -> int:
    return len(text) // 4


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def visible(y: float, idx: int = 0) -> dict:
    return {"visibility": 1.0, "bbox": [10.0, y, 100.0, 20.0], "clickable": False}


def off(y: float = 9000.0) -> dict:
    return {"visibility": 0.0, "bbox": [10.0, y, 100.0, 20.0], "clickable": False}


def link(bid: str, name: str, depth: int = 1, props: dict | None = None) -> str:
    return "\t" * depth + f"[{bid}] link {name!r}"


def compress(tree, props=None, focused=None, budget=200):
    return compress_observation(tree, props, focused, budget=budget, count_tokens=chars4,
                                counter_label="test-chars4")


def test_under_budget_returns_the_standard_text_unchanged():
    tree = "RootWebArea 'x'\n\t[12] button 'Submit'\n\t[13] textbox ''"
    out = compress(tree, budget=1000)
    assert out.text == tree
    assert out.stages == ()
    assert out.omitted == 0 and not out.over_budget
    assert out.token_counter == "test-chars4"


def test_long_text_is_truncated_to_head_and_tail_with_a_read_marker():
    long_text = words(100)
    tree = f"RootWebArea 'x'\n\t[7] paragraph ''\n\t\tStaticText {long_text!r}\n\t[12] button 'Go'"
    out = compress(tree, {"7": visible(10.0)}, budget=100)  # visible paragraph: text is kept
    assert out.stages == ("truncate",)
    assert out.words_omitted == 60
    head = " ".join(f"w{i}" for i in range(20))
    tail = " ".join(f"w{i}" for i in range(80, 100))
    assert head in out.text and tail in out.text
    assert "[… 60 words omitted, read_element('7')]" in out.text
    # the omitted middle is reachable through read_element of the same BID, in full
    full = out.index.read_element("7", 0, 2000)
    assert long_text in full


def test_read_element_chunks_rebuild_the_full_text():
    long_text = words(300)
    tree = f"RootWebArea\n\t[7] paragraph ''\n\t\tStaticText {long_text!r}"
    index = ObsIndex(parse_lines(tree))
    text, offset = "", 0
    while True:
        part = index.read_element("7", offset, 97)
        body, trailer = part.split("\n", 1)
        text += body[len("[7] paragraph: "):]
        match = re.search(r"chars (\d+)-(\d+) of (\d+)", trailer)
        offset = int(match.group(2))
        if "end of element text" in trailer:
            break
    assert text == long_text


def test_read_element_unknown_bid_is_an_error_not_an_exception():
    index = ObsIndex(parse_lines("RootWebArea\n\t[12] button 'Go'"))
    assert index.read_element("99").startswith("error:")
    assert index.find_text("").startswith("error:")
    assert index.find_text("nothing here") == "no matches for 'nothing here'"


def test_find_text_returns_nearest_bid_of_an_omitted_element():
    tree = "RootWebArea\n\t[5] navigation 'Site'\n\t\t[40] link 'Special pages'\n\t\t\tStaticText 'Special pages'"
    index = ObsIndex(parse_lines(tree))
    result = index.find_text("special pages")
    assert result.splitlines()[0].startswith("[40] link:")
    assert "Special pages" in result


def test_bids_are_never_renumbered_and_kept_lines_are_identical():
    lines = [f"\t[{100 + i}] button 'Action {i}'" for i in range(40)]
    tree = "RootWebArea\n" + "\n".join(lines)
    props = {str(100 + i): visible(10 * i) for i in range(40)}
    out = compress(tree, props, budget=120)
    kept_lines = [line for line in out.text.split("\n") if line.startswith("\t[")]
    for line in kept_lines:
        assert line in lines  # byte-identical to the standard output
    assert "omit" in out.stages
    assert out.text.splitlines()[-1].startswith("[… ")
    assert "use find_text(query) or scroll" in out.text.splitlines()[-1]


def test_interactive_nodes_are_not_dropped_while_text_is_still_shown():
    text_lines = [f"\t\tStaticText {words(12, 'x' + str(i))!r}" for i in range(30)]
    buttons = [f"\t[{200 + i}] button 'B{i}'" for i in range(10)]
    tree = "RootWebArea\n" + "\n".join(text_lines + buttons)
    props = {str(200 + i): visible(5 * i) for i in range(10)}
    out = compress(tree, props, budget=400)
    assert out.omitted > 0
    assert out.interactive_bids == frozenset(str(200 + i) for i in range(10))
    assert out.interactive_bids <= out.kept_bids  # nothing interactive dropped here
    assert "spatial" in out.stages and "omit" not in out.stages


def test_spatial_priority_keeps_top_visible_text_and_drops_the_bottom_and_off_screen():
    rows = [f"\t[{300 + i}] paragraph ''\n\t\tStaticText {words(15, 'row' + str(i) + 'x')!r}"
            for i in range(20)]
    tree = "RootWebArea\n" + "\n".join(rows)
    props = {str(300 + i): (visible(40 * i) if i < 10 else off(9000 + i)) for i in range(20)}
    out = compress(tree, props, budget=200)
    assert out.omitted > 0
    kept_rows = [i for i in range(20) if f"row{i}x" in out.text]
    assert kept_rows and max(kept_rows) < 10  # the visible top rows survive; off-screen go first
    assert kept_rows == list(range(len(kept_rows)))  # and the kept visible rows are the top ones


def test_focused_element_is_never_dropped_even_when_over_budget():
    tree = "RootWebArea\n" + "\n".join(f"\t[{400 + i}] button 'Option number {i} long label'"
                                      for i in range(60))
    out = compress(tree, {}, focused="450", budget=20)
    assert "[450]" in out.text
    assert out.over_budget


def test_structural_noise_and_repeated_static_text_are_removed():
    tree = ("RootWebArea\n\tgeneric\n\tnone\n\t[9] generic\n\tStaticText 'Sponsored'\n"
            "\tStaticText 'Sponsored'\n\tStaticText 'Sponsored'\n\t[10] link 'Go'\n"
            "\t\tStaticText 'Go'\n" + "\n".join(f"\t[{500 + i}] link 'L{i}'" for i in range(3)))
    out = compress(tree, {}, budget=40)
    assert out.stages == ("structure",)
    assert out.deduped == 2 and out.omitted == 0
    assert "\tgeneric\n" not in out.text and "\n\tnone\n" not in out.text
    assert "[9] generic" in out.text  # a generic with a BID is not structural noise


def test_omit_line_is_not_a_bid_for_the_policy():
    tree = "RootWebArea\n" + "\n".join(f"\t[{600 + i}] button 'Go {i} label text'" for i in range(80))
    out = compress(tree, {}, budget=100)
    assert out.text.splitlines()[-1].startswith("[… ")
    assert tree_bids(out.text) == out.kept_bids  # the omit line adds no BID
    assert parse_reply("click('…')", out.text) is None


def test_parse_lines_round_trips_repr_names_with_quotes_and_escapes():
    names = ["Turing's \"proof\"", "tab\there", "back\\slash", "plain", ""]
    tree = "RootWebArea\n" + "\n".join(f"\t[{i}] link {n!r}" for i, n in enumerate(names))
    parsed = parse_lines(tree)[1:]
    assert [line.name for line in parsed] == names
    assert [line.bid for line in parsed] == [str(i) for i in range(len(names))]


def test_parent_child_structure_and_full_text():
    tree = ("RootWebArea\n\t[3] paragraph ''\n\t\tStaticText 'Alan '\n\t\t[4] link 'Turing'\n"
            "\t\t\tStaticText 'Turing'\n\t\tStaticText ' was here.'")
    index = ObsIndex(parse_lines(tree))
    assert index.read_element("3") .startswith("[3] paragraph: Alan Turing was here.")
    assert index.read_element("4").startswith("[4] link: Turing")


def test_observation_tool_calls_parse_and_validate():
    tree = "RootWebArea\n\t[12] button 'Submit'\n[… 3 nodes omitted; use find_text(query) or scroll]"
    assert parse_observation_call("read_element('12')") == {"tool": "read_element", "bid": "12",
                                                            "offset": 0, "limit": 500}
    assert parse_observation_call("read_element('12', 40, 100)")["limit"] == 100
    assert parse_observation_call("find_text('Submit')") == {"tool": "find_text", "query": "Submit"}
    assert parse_observation_call("find_text(\"Turing's\")")["query"] == "Turing's"
    assert parse_reply("read_element('12')", tree) == "read_element('12')"
    assert parse_reply("read_element('77')", tree) is None  # not in the tree or a tool result
    assert parse_reply("read_element('77')", tree + "\n[77] link 'Found by find_text'") is not None
    assert parse_reply("find_text('x')", tree) == "find_text('x')"
    assert parse_reply("find_text('')", tree) is None


def test_model_counter_falls_back_when_the_tokenizer_is_missing():
    counter = model_counter("/nonexistent/tokenizer.json")
    assert counter.label.startswith("chars/4 fallback")
    assert not counter.is_model
    assert counter.count("abcd" * 10) == 10
    assert fallback_counter("x").count("") == 0


def test_resolve_history_and_cap_history():
    assert resolve_history("") == v2_obs.HISTORY_DEFAULT
    with pytest.raises(ValueError):
        resolve_history("everything")
    history = [
        {"role": "user", "content": "Goal: g\nCurrent URL: http://a.test\nTree\n" + words(50)},
        {"role": "assistant", "content": "click('12')"},
        {"role": "tool", "content": "Action executed."},
        {"role": "user", "content": "Goal: g\nCurrent URL: http://b.test\nTree\n" + words(50)},
    ]
    assert cap_history(history, "full") == history
    capped = cap_history(history, "latest")
    assert capped[0]["content"] == history_summary("http://a.test", "", "click('12')")
    assert capped[3] == history[3]
    assert "w10" not in capped[0]["content"]


def test_flatten_tree_keeps_clickable_generic_bid():
    pytest.importorskip("browsergym.utils.obs")
    from tiny_eyes.v2_env_server import bids_of
    from tiny_eyes.v2_obs import flatten_tree

    def node(i, role, name, bid=None, kids=()):
        n = {"nodeId": i, "role": {"value": role}, "name": {"value": name}, "childIds": list(kids)}
        return n | ({"browsergym_id": bid} if bid else {})

    axtree = {"nodes": [node("1", "RootWebArea", "", "1", ["2", "4", "5"]),
                        node("2", "generic", "", "12", ["3"]),
                        node("3", "StaticText", "sollicitudin."),
                        node("4", "link", "Home", "13"),
                        node("5", "generic", "", "14", ["6"]),  # not clickable: stays dropped
                        node("6", "StaticText", "plain")]}
    props = {b: {"visibility": 1.0, "bbox": None, "clickable": b != "14", "set_of_marks": True}
             for b in ("1", "12", "13", "14")}
    before = copy.deepcopy(axtree)
    tree = flatten_tree(axtree, props)
    assert axtree == before  # input untouched
    assert tree == ("[1] RootWebArea ''\n\t[12] generic, clickable=True\n"
                    "\t\tStaticText 'sollicitudin.'\n\t[13] link 'Home'\n\tStaticText 'plain'")
    from browsergym.utils.obs import flatten_axtree_to_str
    assert "[12]" not in flatten_axtree_to_str(axtree)  # the bug: BrowserGym drops it
    assert flatten_tree(axtree, None) == flatten_axtree_to_str(axtree)
    assert {"12", "13"} <= set(bids_of(tree))
    assert compress_observation(tree, props).text.count("[12]") == 1


def test_som_boxes_maps_css_to_image_and_ignores_overflow():
    # 332x214 CSS viewport, 498x321 screenshot (MiniWoB zoom 1.5); an offscreen element wider
    # than the page must neither be marked nor move the visible mark
    rects = [("20", 100, 100, 16, 16), ("wide", 0, 50, 2000, 10), ("below", 10, 500, 16, 16)]
    assert v2_obs.som_boxes(rects, (498, 321), (332, 214)) == {
        "20": {"set_of_marks": True, "bbox": [150.0, 150.0, 24.0, 24.0]}}


def test_som_png_marks_only_shown_clickable_bids(monkeypatch):
    import numpy as np

    class Page:
        def evaluate(self, _js, arg):
            self.asked = arg[1]
            return [100, 60, [[b, 10, 10, 20, 20] for b in arg[1]]]

    image = np.full((60, 100, 3), 255, dtype=np.uint8)
    props = {"59": {"clickable": True, "set_of_marks": False},  # CSS icon: clickable, not flagged
             "60": {"set_of_marks": True},  # not in the shown tree
             "61": {"clickable": False}}  # not interactive
    page = Page()
    monkeypatch.delenv("TINY_EYES_V2_SCREENSHOT_SOM", raising=False)
    marked = v2_obs.som_png(image, page, props, frozenset({"59", "61"}))
    assert page.asked == ["59"]
    monkeypatch.setenv("TINY_EYES_V2_SCREENSHOT_SOM", "0")
    plain = v2_obs.som_png(image, Page(), props, frozenset({"59"}))
    assert marked != plain

    class Gone:  # page navigated or closed after capture: keep the plain screenshot, never raise
        def evaluate(self, _js, _arg):
            raise RuntimeError("Execution context was destroyed")

    monkeypatch.delenv("TINY_EYES_V2_SCREENSHOT_SOM", raising=False)
    assert v2_obs.som_png(image, Gone(), props, frozenset({"59"})) == plain


def test_page_history_fits_a_tiny_budget_on_a_single_page():
    from tiny_eyes.v2_obs import page_history
    history = [{"role": "user", "content": "goal " * 20},
               {"role": "assistant", "content": "find_text"}, {"role": "tool", "content": "x" * 200},
               {"role": "assistant", "content": "read_element"}, {"role": "tool", "content": "y" * 200},
               {"role": "assistant", "content": "click"}, {"role": "tool", "content": "latest obs"}]
    out = page_history(history, 0, 400)
    assert out[0] == history[0] and out[-1] == history[-1]
    assert [m["content"] for m in out[2::2][:2]] == ["[previous observation omitted]", "y" * 200]
    assert [m["content"] for m in out[1::2]] == ["find_text", "read_element", "click"]
