from tiny_eyes.v2_policy import parse_reply, select_action, tree_bids
from tiny_eyes.v2_rollouts import (final_answer, is_mixed, render_webshop, retrieved_data,
                                   webshop_request)

SEARCH_PAGE = """
<html><body><script>var x = 1;</script>
<div id="instruction-text"><h4>Instruction: <br> blue toothbrush under $50</h4></div>
<form method="POST" action="/search/s1"><input type="text" name="search_query" placeholder="Search">
<button type="submit">Search</button></form>
<a class="product-link" href="/item_page/s1/B0001/blue/1">Blue Toothbrush Soft</a>
<p>Showing 1 result</p>
</body></html>
"""

PRODUCT_PAGE = """
<html><body><h2>Blue Toothbrush Soft</h2>
<input type="radio" name="color" value="blue" data-url="/item_page/s1/B0001/blue/2">
<input type="radio" name="color" value="pink" data-url="/item_page/s1/B0001/pink/2">
<a href="/search/s1">Back to Search</a>
<form method="POST" action="/done/s1/B0001/blue/2"><button type="submit" class="btn btn-lg purchase">Buy Now</button></form>
</body></html>
"""


def test_render_search_page_has_bids_and_text_mode_lines():
    tree, els = render_webshop(SEARCH_PAGE)
    assert "Showing 1 result" in tree
    assert "[1] searchbox 'Search'" in tree
    assert "[2] link 'Blue Toothbrush Soft'" in tree
    assert els["1"]["role"] == "searchbox" and els["1"]["target"] == "/search/s1"
    assert els["2"]["target"] == "/item_page/s1/B0001/blue/1"
    assert "var x" not in tree  # script text is dropped


def test_render_product_page_maps_radios_back_and_buy():
    tree, els = render_webshop(PRODUCT_PAGE)
    roles = [(e["role"], e["name"]) for e in els.values()]
    assert ("radio", "blue") in roles and ("radio", "pink") in roles
    assert ("link", "Back to Search") in roles
    buy = [e for e in els.values() if e["name"] == "Buy Now"][0]
    assert buy["method"] == "POST" and buy["target"] == "/done/s1/B0001/blue/2"


def test_bids_are_accepted_by_the_frozen_parser():
    tree, _ = render_webshop(SEARCH_PAGE)
    assert tree_bids(tree) == {"1", "2"}
    assert parse_reply("click('2')", tree) == "click('2')"
    assert parse_reply("fill('1', 'blue toothbrush')", tree) == "fill('1', 'blue toothbrush')"
    action, dropped = select_action("click('9')\nclick('2')", tree)
    assert action == "click('2')" and dropped == ["click('9')"]


def test_webshop_request_mapping():
    _, els = render_webshop(SEARCH_PAGE)
    assert webshop_request("fill('1', 'blue toothbrush')", els) == {
        "method": "POST", "target": "/search/s1", "search": "blue toothbrush"}
    assert webshop_request("click('2')", els) == {
        "method": "GET", "target": "/item_page/s1/B0001/blue/1", "search": None}
    assert webshop_request("click('1')", els) == {"noop": True}  # focus on the search box
    assert webshop_request("hover('2')", els) is None  # no WebShop equivalent
    assert webshop_request("click('7')", els) is None  # stale or unknown BID
    assert webshop_request("fill('2', 'x')", els) is None  # fill only on the search box
    _, prod = render_webshop(PRODUCT_PAGE)
    buy = [k for k, v in prod.items() if v["name"] == "Buy Now"][0]
    assert webshop_request(f"click('{buy}')", prod)["method"] == "POST"


def test_final_answer_and_retrieved_data():
    assert final_answer("thinking\nsend_msg_to_user('[6]')") == "[6]"
    assert final_answer("send_msg_to_user \"5\"") == "5"
    assert final_answer("send_msg_to_user('Ava Brown')") == "Ava Brown"
    assert final_answer("click('3')") is None
    assert retrieved_data("[6]") == [6]
    assert retrieved_data("36.39") == [36.39]
    assert retrieved_data("janesmith456@yahoo.com") == ["janesmith456@yahoo.com"]


def test_is_mixed():
    assert is_mixed([0.0, 1.0, 0.0])
    assert not is_mixed([0.0] * 8)
    assert not is_mixed([0.5, 0.5000000001])


ITEM_PAGE = """
<div class="radio-toolbar"><h4>size</h4>
<input type="radio" id="radio_size0" name="size" value="large" data-url="/item_page/s1/B1/k/1/{'size': 'large'}">
<label for="radio_size0">large</label>
<input type="radio" id="radio_size1" name="size" value="x-large" data-url="/item_page/s1/B1/k/1/{'size': 'x-large'}">
<label for="radio_size1">x-large</label></div>
<div class="radio-toolbar"><h4>color</h4>
<input type="radio" name="color" value="red" checked data-url="/item_page/s1/B1/k/1/{'color': 'red'}">
</div>
"""


def test_render_radios_show_group_and_selected_state():
    url = "/item_page/s1/B1/k/1/%7B%27size%27%3A%20%27x-large%27%7D"
    tree, els = render_webshop(ITEM_PAGE, url)
    assert "[1] radio size 'large'\n" in tree
    assert "[2] radio size 'x-large' (selected)" in tree
    assert "[3] radio color 'red' (selected)" in tree  # checked attribute
    assert els["2"]["name"] == "x-large"
    assert els["2"]["target"] == "/item_page/s1/B1/k/1/{'size': 'x-large'}"
    assert "(selected)" not in render_webshop(ITEM_PAGE)[0].split("color")[0]


def test_shop_server_errors_are_retried_but_missing_pages_are_not(monkeypatch):
    import urllib.error
    import pytest
    from tiny_eyes import v2_rollouts as R
    calls = []

    def fake(codes):
        def urlopen(request, timeout):
            calls.append(request)
            code = codes[min(len(calls), len(codes)) - 1]
            if code != 200:
                raise urllib.error.HTTPError("u", code, "x", {}, None)
            return "page"
        calls.clear()
        monkeypatch.setattr(R.urllib.request, "urlopen", urlopen)

    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    fake([500, 200])
    assert R.open_retry("r", 1) == "page" and len(calls) == 2
    for code, tries in ((500, 3), (404, 1)):
        fake([code])
        with pytest.raises(urllib.error.HTTPError):
            R.open_retry("r", 1)
        assert len(calls) == tries
