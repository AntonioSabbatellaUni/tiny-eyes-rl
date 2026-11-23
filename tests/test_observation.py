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


def test_object_on_text_is_merged():
    # Mirage puts a "text box" exactly on the Submit label; the real field is elsewhere
    m = {"text": [{"string": "Submit", "bbox": [200, 700, 360, 840], "score": 0.9}],
         "objects": [{"name": "text box", "bbox": [190, 690, 370, 850], "score": 0.8},
                     {"name": "text box", "bbox": [150, 420, 570, 560], "score": 0.7}]}
    els = elements(m, 498, 321)
    assert [(e.id, e.kind, e.label) for e in els] == [(1, "text/text box", "Submit"),
                                                      (2, "text box", "")]
    assert render(els).splitlines()[0] == '[1] "Submit" (text/text box) @ (139, 247)'


def test_merge_can_be_disabled_and_far_objects_stay():
    m = {"text": [{"string": "Submit", "bbox": [200, 700, 360, 840], "score": 0.9}],
         "objects": [{"name": "text box", "bbox": [190, 690, 370, 850], "score": 0.8}]}
    assert len(elements(m, 498, 321, merge_px=0)) == 2
    assert [e.kind for e in elements(MIRAGE, 1024, 640)] == ["text", "button"]  # 130 px apart
