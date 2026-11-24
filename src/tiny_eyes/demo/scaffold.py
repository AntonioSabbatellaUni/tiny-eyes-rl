"""Free-URL demo v2 only. DOM roles annotate existing Mirage boxes, never add targets."""

from dataclasses import replace
import json

from tiny_eyes.actions import ActionError, parse
from tiny_eyes.demo.helpers import filter_observation, pixel_hash
from tiny_eyes.policy import MAX_ACTIONS, extract_actions


def reply_plan(raw):
    actions = extract_actions(raw, max_n=1000)
    done = [a for a in actions if a.startswith("done(") and not a[5:-1].strip()]
    terminal = bool(done)
    browser = actions[: actions.index(done[0])] if terminal else actions
    return browser, terminal, browser[:MAX_ACTIONS] + (["done()"] if terminal else [])


class RepeatGuard:
    def __init__(self):
        self.failed = set()

    def key(self, obs, action, point):
        try:
            name, args = parse(action)
        except ActionError:
            return pixel_hash(obs.screenshot), "invalid", action, ""
        if name in ("zoom", "done"):
            return None
        target = tuple(point) if point is not None else action
        text = (
            args[1:]
            if name in ("fill", "click_text")
            else args
            if name in ("type", "press", "scroll")
            else []
        )
        return pixel_hash(obs.screenshot), name, target, json.dumps(text, ensure_ascii=False)

    def error(self, key):
        return (
            (
                "Repeat guard: this action already failed on identical page pixels; "
                "choose a different target, zoom or scroll."
            )
            if key in self.failed
            else None
        )

    def remember(self, key, before, after, error):
        if key is not None and (
            error or pixel_hash(before.screenshot) == pixel_hash(after.screenshot)
        ):
            self.failed.add(key)


_DOM_ROLES = """() => ({width: innerWidth, controls: [...document.querySelectorAll(
  'input:not([type=hidden]), textarea, [contenteditable]:not([contenteditable=false]), a[href], button, [role=button]')]
  .map(e => {
    const b=e.getBoundingClientRect(), s=getComputedStyle(e), tag=e.tagName.toLowerCase();
    const role=tag==='a'?'link':tag==='button'||e.getAttribute('role')==='button'||
      (tag==='input'&&['submit','button','reset'].includes(e.type))?'button':'input';
    const name=(e.getAttribute('aria-label')||e.innerText||e.value||e.title||'').trim().replace(/\\s+/g,' ').slice(0,80);
    return {role, name: role==='input'?'':name, placeholder: (e.getAttribute('placeholder')||'').slice(0,200),
      box:[b.left,b.top,b.right,b.bottom], visible:b.width>0&&b.height>0&&
      b.bottom>0&&b.right>0&&b.top<innerHeight&&b.left<innerWidth&&
      s.visibility!=='hidden'&&s.display!=='none'};
  }).filter(e=>e.visible)})"""


def mark_roles(obs, controls, scale, cap=30):
    """Original Mirage order is confidence order. Preserve boxes, add roles, then renumber."""
    original = len(obs.elements)
    obs = filter_observation(obs)
    marked, verified, best, dom_names = [], {}, {}, {}
    for element in obs.elements:
        x1, y1, x2, y2 = element.box
        area = max(1, (x2 - x1) * (y2 - y1))
        candidates = []
        for index, control in enumerate(controls):
            a, b, c, d = [v * scale for v in control["box"]]
            overlap = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
            control_area = max(1, (c - a) * (d - b))
            if (
                a <= element.x <= c
                and b <= element.y <= d
                and (
                    area <= control_area * 2
                    or (
                        control["role"] != "input"
                        and element.kind.startswith("text")
                        and y2 - y1 <= (d - b) * 2
                    )
                )
                and overlap / min(area, control_area) >= 0.5
            ):
                candidates.append((overlap / area, -control_area, index, control, overlap / control_area))
        if candidates:
            _, _, index, control, score = max(candidates, key=lambda item: item[:2])
            verified[element.id] = (control["role"], index)
            label = element.label
            if not label and control["role"] == "input":
                label = control.get("placeholder", "")
            if not label and control.get("name"):
                dom_names[element.id] = control["name"]
            # Training vocabulary: MiniWoB fields are `text box`, links plain text.
            kind = {"input": "text box", "button": "button", "link": "text"}[control["role"]]
            element = replace(element, kind=kind, label=label)
            if control["role"] != "link" and score > best.get(index, (-1, None))[0]:
                best[index] = (score, element.id)
        marked.append(element)
    # One model element per real input/button: Mirage often boxes the field, its icon and
    # its placeholder separately; keep the best-overlapping box, drop the rest.
    keep_ids = {element_id for _, element_id in best.values()}
    duplicates = [e for e in marked if e.id in verified and verified[e.id][0] != "link"
                  and e.id not in keep_ids]
    # The kept box may be the unlabelled frame; carry over its duplicates' OCR text.
    by_control = {}
    for e in duplicates:
        by_control.setdefault(verified[e.id][1], []).append(e.label)
    relabel = {}
    for index, (_, element_id) in best.items():
        texts = [t for t in by_control.get(index, []) if t]
        if texts:
            relabel[element_id] = max(texts, key=len)
    # Prefer visible OCR text (matches the screenshot); DOM name only as a last resort.
    marked = [replace(e, label=relabel.get(e.id) or dom_names.get(e.id, ""))
              if not e.label else e for e in marked if e not in duplicates]
    order = {"input": 0, "button": 1, "link": 2}
    controls = [e for e in marked if e.id in verified]
    fields = [e for e in controls if verified[e.id][0] == "input"]

    def near_field(e):
        # MiniWoB habit: fill(field); click(next id). Put the button nearest a field next.
        if verified[e.id][0] != "button" or not fields:
            return (False, 0)
        # Submit buttons sit on the field's row; prefer same row, then distance.
        return min((abs(e.y - f.y) > 40, (e.x - f.x) ** 2 + (e.y - f.y) ** 2) for f in fields)

    controls.sort(key=lambda e: (order[verified[e.id][0]], near_field(e)))
    rest = [e for e in marked if e.id not in verified]
    objects = [e for e in rest if not (e.kind == "text" or e.kind.startswith("text/"))]
    text_budget = max(0, cap - len(controls) - len(objects))
    kept, dropped = [], 0
    for e in rest:
        plain = e.kind == "text" or e.kind.startswith("text/")
        if plain and text_budget == 0:
            dropped += 1
        else:
            kept.append(e)
            text_budget -= int(plain)
    ordered = controls + kept
    return replace(obs, elements=[replace(e, id=i + 1) for i, e in enumerate(ordered)]), dict(
        role_counts={
            role: sum(verified[e.id][0] == role for e in controls)
            for role in ("input", "button", "link")
        },
        duplicates_dropped=len(duplicates),
        containers_dropped=original - len(marked),
        text_dropped=dropped,
    )


async def role_observation(obs, page):
    try:
        data = await page.evaluate(_DOM_ROLES)
        return mark_roles(obs, data["controls"], obs.screenshot.width / data["width"])
    except Exception as exc:
        # Navigation can invalidate the document between screenshot and role inspection.
        return mark_roles(obs, [], 1)[0], {"role_error": str(exc)}


def blocked_reason(state, status=None):
    if status is not None and status >= 400:
        return f"HTTP {status}"
    if "/home-error/418" in state.get("url", ""):
        return "DuckDuckGo 418 error page"
    text = (state.get("title", "") + "\n" + state.get("text", "")).casefold()
    for phrase in (
        "if this persists",
        "if error persists",
        "unexpected error. please try again",
        "our support email address includes an anonymized error code",
        "unfortunately, bots use duckduckgo too",
        "verify you are human",
        "confirm you are a human",
        "complete the captcha",
        "please complete the following challenge",
        "access denied",
        "this site can’t be reached",
    ):
        if phrase in text:
            return phrase
    if "captcha" in state.get("title", "").casefold():
        return "CAPTCHA challenge"
    return ""


class PageStatus:
    def __init__(self, page):
        self.page, self.status = page, None
        page.on("response", self.response)

    def response(self, response):
        try:
            if response.request.is_navigation_request() and response.frame == self.page.main_frame:
                self.status = response.status
        except Exception:
            pass  # Detached frames have no reliable document status; inspect the page instead.

    async def blocked(self):
        state = {"url": self.page.url}
        try:
            state["title"] = await self.page.title()
            state["text"] = (await self.page.locator("body").inner_text(timeout=1500))[:30000]
        except Exception:
            pass
        return blocked_reason(state, self.status)
