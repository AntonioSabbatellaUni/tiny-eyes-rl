"""The checker of the Freefall mock-app tasks: the requested change happened and nothing else did."""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "freefall"))
from tasks import EXAM, TRAIN, T, check  # noqa: E402

STATE = {
    "currentDate": "2026-12-28T10:00:00Z",
    "lists": {"list-1": {"id": "list-1", "title": "Backlog", "cardIds": ["c1", "c2"]}},
    "cards": {
        "c1": {"id": "c1", "title": "Design System Draft", "listId": "list-1", "comments": []},
        "c2": {
            "id": "c2",
            "title": "Database schema design",
            "listId": "list-1",
            "archived": False,
        },
    },
}


def task(text):
    return next(k for k in T if text in k["goal"])


def score(goal_task, change):
    state = copy.deepcopy(STATE)
    change(state)
    return check(goal_task, STATE, state)[0]


def test_edit_is_rewarded_only_when_it_is_the_only_change():
    edit = task('Rename the card "Design System Draft"')

    def rename(s, title="Design System v2"):
        s["cards"]["c1"]["title"] = title

    def rename_and(change):
        return lambda s: (rename(s), change(s))

    assert score(edit, lambda s: None) == 0
    assert score(edit, rename) == 1
    assert score(edit, lambda s: rename(s, "Design System")) == 0
    # The app's own bookkeeping is ignored; other edits and deletions are not.
    assert score(edit, rename_and(lambda s: s["cards"]["c1"].update(updatedAt="now"))) == 1
    assert score(edit, rename_and(lambda s: s["cards"]["c2"].update(archived=True))) == 0
    assert score(edit, rename_and(lambda s: s["cards"].pop("c2"))) == 0
    assert check(edit, None, STATE)[0] is None  # no saved state: not a failure of the model


def test_new_record_must_be_right_and_created_once():
    edit = task('Add a card named "Order new laptops"')

    def add(s, key="c3", **over):
        card = {"id": key, "title": "Order new laptops", "listId": "list-1", **over}
        s["cards"][key] = card
        s["lists"]["list-1"]["cardIds"].append(key)

    assert score(edit, add) == 1
    assert score(edit, lambda s: add(s, listId="list-2")) == 0
    assert score(edit, lambda s: (add(s), add(s, "c4"))) == 0


def test_splits_do_not_share_apps_or_tasks():
    ids = [k["id"] for k in T]
    assert len(ids) == len(set(ids)) == 113
    assert {k["app"] for k in T if k["split"] == "exam"} == set(EXAM)
    assert not set(EXAM) & set(TRAIN)
    assert not {k["goal"] for k in T if k["split"] == "dev"} & {
        k["goal"] for k in T if k["split"] == "train"
    }
