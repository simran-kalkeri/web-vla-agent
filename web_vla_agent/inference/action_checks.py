"""
Checks around each real browser action (self-correcting grounding, live part).

Before an action, `precheck` asks whether the element the model picked can take
it: is it still the same element, visible, enabled, not covered by something
else, and of the right kind (a text field for TYPE, a <select> holding the
option for SELECT)?

After an action, `postcheck` asks whether the page responded the way the action
should make it: the typed value is in the field, the option is selected, or a
click changed something (URL, title, text, structure, focus, element state).

Both are pure functions over small dicts so they can be tested without a
browser. The JavaScript that collects those dicts is below; the browser
environment runs it (environment/playwright_env.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

# Finds an element by the agent's node_id exactly as the action code does
# (data-backend-node-id first, else the n-th element under <body>).
_RESOLVE_JS = """
const resolve = (id) => {
    let el = document.querySelector(`[data-backend-node-id="${id}"]`);
    if (el) return el;
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT, null, false);
    let n = 0, node = walker.currentNode;
    while (node && n <= id) {
        if (n === id) return node;
        n++; node = walker.nextNode();
    }
    return null;
};
"""

INSPECT_JS = "(id) => {" + _RESOLVE_JS + """
    const el = resolve(id);
    if (!el) return {found: false};
    const tag = el.tagName.toLowerCase();
    // <option> has no box of its own: judge it by its <select>
    const box = (tag === 'option' && el.parentElement) ? el.closest('select') || el : el;
    box.scrollIntoView({block: 'center', inline: 'center'});
    const r = box.getBoundingClientRect();
    const s = getComputedStyle(box);
    const visible = s.display !== 'none' && s.visibility !== 'hidden' &&
        parseFloat(s.opacity || '1') > 0 && r.width > 0 && r.height > 0;
    let covered = false, coveredBy = '';
    if (visible) {
        const x = r.left + r.width / 2, y = r.top + r.height / 2;
        if (x >= 0 && y >= 0 && x < innerWidth && y < innerHeight) {
            const top = document.elementFromPoint(x, y);
            const ok = top && (top === box || box.contains(top) ||
                               (top.control && top.control === box) ||
                               (top.tagName === 'LABEL' && top.contains(box)));
            if (top && !ok) {
                covered = true;
                coveredBy = top.tagName.toLowerCase() + (top.id ? '#' + top.id : '') +
                    (typeof top.className === 'string' && top.className ? '.' + top.className.split(' ')[0] : '');
            }
        }
    }
    const typeAttr = (el.getAttribute('type') || '').toLowerCase();
    const editable = (tag === 'textarea') || el.isContentEditable ||
        (tag === 'input' && !['button','submit','reset','checkbox','radio','file',
                              'image','hidden','range','color'].includes(typeAttr)) ||
        ['textbox','searchbox','combobox'].includes((el.getAttribute('role') || '').toLowerCase());
    const options = tag === 'select'
        ? Array.from(el.options).map(o => ({text: o.text, value: o.value})) : [];
    return {
        found: true, tag: tag, type: typeAttr,
        // everything the candidate list may have used as this element's text
        text: [el.innerText, el.value, el.getAttribute('placeholder'), el.getAttribute('aria-label'),
               el.getAttribute('title'), el.getAttribute('name'), el.getAttribute('alt')]
              .filter(Boolean).join(' ').slice(0, 400),
        visible: visible, covered: covered, covered_by: coveredBy,
        disabled: !!el.disabled || el.getAttribute('aria-disabled') === 'true' ||
                  !!el.closest('fieldset[disabled]'),
        editable: editable, options: options,
    };
}"""

SIGNATURE_JS = "(id) => {" + _RESOLVE_JS + """
    const el = id >= 0 ? resolve(id) : null;
    const body = document.body;
    const text = body ? body.innerText : '';
    let h = 0;
    for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) | 0;
    const a = document.activeElement;
    let target = null;
    if (el) {
        const tag = el.tagName.toLowerCase();
        target = {
            tag: tag,
            value: ('value' in el) ? String(el.value) : (el.isContentEditable ? el.innerText : null),
            checked: ('checked' in el) ? !!el.checked : null,
            open: ('open' in el) ? !!el.open : null,
            expanded: el.getAttribute('aria-expanded'),
            selected: el.getAttribute('aria-selected'),
            pressed: el.getAttribute('aria-pressed'),
            class_name: typeof el.className === 'string' ? el.className : '',
            selected_text: (tag === 'select' && el.selectedIndex >= 0) ? el.options[el.selectedIndex].text : null,
            is_active: el === document.activeElement,
        };
    }
    return {
        url: location.href, title: document.title,
        text_hash: h, text_len: text.length,
        html_len: body ? body.innerHTML.length : 0,
        n_elements: document.getElementsByTagName('*').length,
        active: a ? a.tagName.toLowerCase() + '#' + (a.id || '') + '@' + (a.getAttribute('name') || '') : '',
        dialogs: document.querySelectorAll('dialog[open], [role="dialog"]:not([hidden]), [aria-modal="true"]').length,
        target: target,
    };
}"""

HANDLE_JS = "(id) => {" + _RESOLVE_JS + "return resolve(id); }"

# Attributes of the clicked element whose change counts as the click working
# (a checkbox ticks, a menu opens, a tab becomes selected).
_TARGET_STATE = ("value", "checked", "open", "expanded", "selected", "pressed", "class_name")
# Page-level fields whose change counts as the click working.
_PAGE_STATE = ("url", "title", "text_hash", "html_len", "n_elements", "dialogs")
_FIELD_TAGS = ("input", "textarea", "select")
_ERROR_TITLES = ("404", "not found", "page not found", "server error", "500 internal", "502 bad gateway")


@dataclass
class Check:
    ok: bool
    reason: str = ""      # short code: missing, changed, hidden, covered, no-effect, ...
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _norm(s: Any) -> str:
    return " ".join(str(s or "").split()).lower()


def precheck(action: Dict[str, Any], candidate: Dict[str, Any], info: Dict[str, Any]) -> Check:
    """Can the element the model picked take this action right now?"""
    if not info or not info.get("found"):
        return Check(False, "missing", "the element is no longer on the page")
    want_tag = _norm(candidate.get("tag"))
    if want_tag and info.get("tag") != want_tag:
        return Check(False, "changed", f"expected <{want_tag}>, found <{info.get('tag')}>")
    want_text = _norm(candidate.get("text"))[:30]
    if want_text and want_text not in _norm(info.get("text")):
        return Check(False, "changed", f"expected text {want_text!r}")
    if not info.get("visible"):
        return Check(False, "hidden")
    if info.get("disabled"):
        return Check(False, "disabled")
    if info.get("covered"):
        return Check(False, "covered", f"covered by {info.get('covered_by')}")

    act = str(action.get("action", "")).upper()
    if act == "TYPE" and not info.get("editable"):
        return Check(False, "not-typeable", f"<{info.get('tag')}> does not take text")
    if act == "SELECT":
        if info.get("tag") != "select":
            return Check(False, "not-select", f"<{info.get('tag')}> is not a dropdown")
        value = _norm(action.get("value"))
        if value and not any(value in (_norm(o.get("text")), _norm(o.get("value")))
                             for o in info.get("options", [])):
            return Check(False, "no-such-option", f"no option {action.get('value')!r}")
    return Check(True)


def postcheck(action: Dict[str, Any], before: Dict[str, Any], after: Dict[str, Any]) -> Check:
    """Did the page respond the way this action should make it respond?"""
    title_before, title_after = _norm(before.get("title")), _norm(after.get("title"))
    if any(t in title_after for t in _ERROR_TITLES) and not any(t in title_before for t in _ERROR_TITLES):
        return Check(False, "error-page", f"landed on {after.get('title')!r}")

    act = str(action.get("action", "")).upper()
    target: Optional[Dict[str, Any]] = after.get("target")
    if act == "TYPE":
        got = (target or {}).get("value")
        if got is None or _norm(got) != _norm(action.get("value")):
            return Check(False, "value-not-set", f"field holds {got!r}")
        return Check(True)
    if act == "SELECT":
        want = _norm(action.get("value"))
        got = {_norm((target or {}).get("selected_text")), _norm((target or {}).get("value"))}
        if want not in got:
            return Check(False, "option-not-selected", f"selected {(target or {}).get('selected_text')!r}")
        return Check(True)
    if act == "CLICK":
        if any(before.get(k) != after.get(k) for k in _PAGE_STATE):
            return Check(True)
        # Focus counts only if it moved to a field we clicked, or to another
        # element (a dialog focusing its input). A real click also focuses a
        # plain button, which on its own says nothing about the click working.
        if before.get("active") != after.get("active"):
            if not (target and target.get("is_active")) or target.get("tag") in _FIELD_TAGS:
                return Check(True)
        tb = before.get("target")
        if tb and target and tb.get("tag") == target.get("tag") and \
                any(tb.get(k) != target.get(k) for k in _TARGET_STATE):
            return Check(True)
        return Check(False, "no-effect", "nothing on the page changed")
    return Check(True)
