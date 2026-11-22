from tiny_eyes.observation import elements, render, to_pixels, zoom_box

MIRAGE = {
    "text": [{"string": "Login", "bbox": [458, 668, 538, 722], "score": 0.64}],
    "objects": [{"name": "button", "bbox": [360, 443, 643, 539], "score": 0.66}],
}


def test_to_pixels_centre():
    # box measured on the synthetic login page: true button centre is (512, 445)
    assert to_pixels([458, 668, 538, 722], 1024, 640) == (510, 445)


def test_text_ranks_before_objects():
    els = elements(MIRAGE, 1024, 640)
    assert [e.kind for e in els] == ["text", "button"]
    assert els[0].label == "Login"


def test_max_items_caps_list():
    many = {"text": [{"string": str(i), "bbox": [0, 0, 10, 10]} for i in range(100)]}
    assert len(elements(many, 100, 100, max_items=5)) == 5


def test_render_format():
    out = render(elements(MIRAGE, 1024, 640))
    assert out.splitlines()[0] == '[1] "Login" (text) @ (510, 445)'
    assert out.splitlines()[1].startswith("[2] <button> (button)")


def test_zoom_box_centred_and_clamped():
    assert zoom_box(250, 160, 200, 500, 320) == (125, 80, 375, 240)  # 2x in the middle
    assert zoom_box(0, 0, 400, 500, 320) == (0, 0, 125, 80)  # clamped at the corner
    assert zoom_box(10, 10, 100, 500, 320) == (0, 0, 500, 320)  # 100% = no zoom


def test_zoomed_elements_map_back_to_page():
    crop = {"text": [{"string": "Go", "bbox": [0, 0, 1000, 1000], "score": 1}]}
    (e,) = elements(crop, 100, 50, offset=(200, 100))
    assert (e.x, e.y) == (250, 125)
    assert e.box == (200, 100, 300, 150)
