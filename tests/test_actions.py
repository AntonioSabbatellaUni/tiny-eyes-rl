import pytest

from tiny_eyes.actions import ActionError, parse, to_browsergym, word_x, zoom_args
from tiny_eyes.observation import Element

LINE = Element(1, "text", "eu nam pulvinar odio", 100, 50, box=(0, 40, 200, 60))
BTN = Element(2, "text", "Submit", 80, 170, box=(60, 160, 100, 180))


def test_parse():
    assert parse('click_text(3, "a b")') == ("click_text", [3, "a b"])
    assert parse("done()") == ("done", [])


def test_word_x_interpolates_inside_line():
    # "pulvinar" spans chars 7..15 of 20 -> centre at 11/20 of the box width
    assert word_x(LINE, "Pulvinar") == 110


def test_translate_actions():
    els = [LINE, BTN]
    assert to_browsergym("click(2)", els) == "mouse_click(80, 170)"
    assert to_browsergym('click_text(1, "odio")', els) == "mouse_click(180, 50)"
    assert to_browsergym("click_xy(5, 6)", els) == "mouse_click(5, 6)"
    assert to_browsergym('type("Myron")', els) == 'keyboard_type("Myron")'
    assert to_browsergym('press("Enter")', els) == 'keyboard_press("Enter")'
    assert to_browsergym("done()", els) is None
    assert to_browsergym('scroll("down")', els) == "scroll(0, 300)"
    assert to_browsergym('scroll("up")', els) == "scroll(0, -300)"
    assert to_browsergym('fill(2, "Myron")', els).splitlines() == [
        "mouse_click(80, 170)", 'keyboard_press("Control+a")', 'keyboard_type("Myron")']


@pytest.mark.parametrize("bad", ["click(9)", "fly(1)", "click(", 'click_text(1, "zzz")', "click(1, 2)", 'scroll("left")'])
def test_invalid_actions_raise(bad):
    with pytest.raises(ActionError):
        to_browsergym(bad, [LINE, BTN])


def test_zoom_args():
    assert zoom_args("zoom(120, 80, 300)") == (120, 80, 300)
    assert zoom_args("click(1)") is None
    for bad in ["zoom(1, 2)", "zoom(1, 2, 50)", "zoom(1, 2, 5000)", 'zoom("a", 2, 200)']:
        with pytest.raises(ActionError):
            zoom_args(bad)
