import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("action_type_check", ROOT / "scripts/v2/action_type_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

TREE = "\t[10] searchbox 'Search'\n\t[11] button 'Go'\n\t[12] checkbox 'Mushroom'\n\t[13] combobox 'Size'\n"


def test_verbs_that_fit_their_element_pass():
    for action in ("fill('10', 'hammer')", "click('11')", "click('12')", "select_option('13', 'Large')",
                   "press('10', 'Enter')", "press('10', 'Control+a')", "fill('13', 'x')"):
        assert check.mismatch(action, TREE) is None, action


def test_verbs_on_the_wrong_element_are_flagged():
    assert check.mismatch("fill('11', 'x')", TREE) == "fill on button"
    assert check.mismatch("fill('12', 'yes')", TREE) == "fill on checkbox"
    assert check.mismatch("select_option('10', 'a')", TREE) == "select_option on searchbox"
    assert check.mismatch("press('10', '12.58')", TREE) == "press with text '12.58'"
    assert check.mismatch("fill('99', 'x')", TREE) == "fill on None"  # unknown BID


def test_main_reports_per_model(tmp_path, capsys):
    path = tmp_path / "trajectory.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"type": "start", "model": "m"},
        {"type": "step", "tree": TREE, "action": "fill('11', 'x')"},
        {"type": "step", "tree": TREE, "action": "click('11')"}]) + "\n")
    check.main([str(path)])
    assert capsys.readouterr().out.strip() == "m: 1/2 wrong verb for element (50%)  [fill on button x1]"
