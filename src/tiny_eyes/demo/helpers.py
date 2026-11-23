"""Optional FREE-URL DEMO helpers. Never imported by training/eval environments or prompts.

focused_field deliberately reads DOM state: only document.activeElement's tag/type/value/
placeholder, never element discovery or action targeting. Training/eval remain pixel-only.
"""
from dataclasses import replace
import hashlib
import json

def filter_observation(obs):
    """Demo-only: discard giant perception containers without changing retained ids."""
    width, height = obs.screenshot.size
    # shortcut: this can hide real large controls; refine container rules for broader form coverage.
    kept = [e for e in obs.elements if
            max(0, e.box[2]-e.box[0])*max(0, e.box[3]-e.box[1]) <= width*height*.35]
    return replace(obs, elements=kept)


def labelled_action(action, elements):
    from tiny_eyes.actions import ActionError, parse

    try:
        name, args = parse(action)
        if name not in ('click', 'click_text', 'fill') or not args:
            return action
        element = next((e for e in elements if e.id == args[0]), None)
        if element is None:
            return action + ' [id not in this observation]'
        label = (json.dumps(element.label[:160], ensure_ascii=False) if element.label else
                 '<' + element.kind[:160] + '>')
        return action + ' [' + label + ']'
    except ActionError:
        return action


NO_CHANGE = '(the page did not change after your actions)'
_FOCUS = """() => {
  const e = document.activeElement;
  if (!e) return null;
  const tag = e.tagName.toLowerCase(), type = (e.type || '').toLowerCase();
  const textTypes = ['text', 'search', 'email', 'url', 'tel', 'password', 'number'];
  if (tag !== 'textarea' && !(tag === 'input' && textTypes.includes(type))) return null;
  return {tag, type, value: type === 'password' ? '[redacted]' : e.value.slice(0, 500),
          placeholder: (e.placeholder || '').slice(0, 200)};
}"""


def pixel_hash(image):
    return hashlib.blake2b(image.tobytes() + str((image.size, image.mode)).encode(),
                           digest_size=16).digest()


def typed(actions):
    from tiny_eyes.actions import ActionError, parse

    for action in actions:
        try:
            if parse(action)[0] in ('fill', 'type'):
                return True
        except ActionError:
            pass
    return False


def field_line(field):
    if not field:
        return '(no text field is focused)'
    attrs = ''
    if field['tag'] == 'input':
        attrs += ' type=' + field['type']
    if field.get('placeholder'):
        attrs += ' placeholder=' + json.dumps(field['placeholder'], ensure_ascii=False)
    return (f'(focused field: <{field["tag"]}{attrs}> contains '
            + json.dumps(field['value'], ensure_ascii=False) + ')')


async def focused_field(page):
    """DEMO-ONLY DOM helper, opt-in for free URLs; not a training/eval observation."""
    try:
        return field_line(await page.evaluate(_FOCUS))
    except Exception:
        return '(focused field unavailable while the page is navigating or closed)'


def policy_text(obs, enabled, focused=''):
    if not enabled:
        return obs.text
    width, height = obs.screenshot.size
    return (f'(screen size: {width}x{height} pixels; action coordinates use these pixels)\n'
            + '(element ids are renumbered at every observation)\n'
            + obs.text + ('\n' + focused if focused else ''))
