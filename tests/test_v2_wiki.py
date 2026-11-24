from tiny_eyes.v2_wiki import (
    exact_match_reward,
    extract_infobox_rows,
    infobox_value,
    normalize_answer,
)

HTML = """
<html><body><table class="infobox geography">
<tr><th>Capital</th><td><a>Wellington</a><sup class="reference">[1]</sup></td></tr>
<tr><th>Population</th><td>1,500,000 [2]</td></tr>
<tr><th>Flag</th><td><table><tr><td>img</td></tr></table></td></tr>
<tr><td>no header</td></tr>
</table>
<p>Body text.</p>
</body></html>
"""


def test_normalize_strips_citations_case_and_space():
    assert normalize_answer("  Wellington [1]. ") == "wellington"
    assert normalize_answer(None) == ""


def test_exact_match_reward_is_binary():
    assert exact_match_reward("Wellington", "wellington") == 1.0
    assert exact_match_reward("Wellington", " Wellington. ") == 1.0
    assert exact_match_reward("Wellington", "Auckland") == 0.0
    assert exact_match_reward("Wellington", "") == 0.0
    assert exact_match_reward("", "") == 0.0


def test_extract_infobox_rows_skips_nested_and_headerless_rows():
    rows = extract_infobox_rows(HTML)
    assert rows == [("Capital", "Wellington"), ("Population", "1,500,000")]


def test_infobox_value_lookup_is_label_normalised():
    assert infobox_value(HTML, "capital") == "Wellington"
    assert infobox_value(HTML, "Flag") is None
    assert infobox_value(HTML, "Missing") is None
