"""The action checks against a real browser (headless Chromium) on tests/fixtures/check_page.html.

Each element on the page is a trap a web agent meets: a button under a cookie
banner, a disabled or hidden button, a button with no handler, one that ignores
script clicks, a field that rejects script typing, a dropdown, and a link to a
404 page. Skipped when Playwright or its Chromium build is not installed.

    pip install playwright && python -m playwright install chromium
    python -m pytest tests/test_action_checks_live.py -v
"""
import asyncio
from pathlib import Path

import pytest

pytest.importorskip("playwright")

from environment.playwright_env import BrowserEnvironment, WebAction  # noqa: E402
from inference.action_checks import postcheck, precheck  # noqa: E402

PAGE = (Path(__file__).parent / "fixtures" / "check_page.html").resolve().as_uri()

# (element id, tag, text, action, value) -> what should happen:
# ("pre", reason) the check stops it before acting;
# ("post", "ok") it works first time; ("repair", ok?) it needs the real-input retry;
# ("post", reason) the action ran but the page shows it failed.
CASES = [
    ("add to cart", 1, "button", "Add to cart", "CLICK", "", ("post", "ok")),
    ("button under a cookie banner", 2, "button", "Checkout", "CLICK", "", ("pre", "covered")),
    ("disabled button", 3, "button", "Pay now", "CLICK", "", ("pre", "disabled")),
    ("hidden button", 4, "button", "Hidden offer", "CLICK", "", ("pre", "hidden")),
    ("button with no handler", 5, "button", "Apply coupon", "CLICK", "", ("repair", "no-effect")),
    ("button that ignores script clicks", 6, "button", "Save for later", "CLICK", "", ("repair", "ok")),
    ("plain text field", 7, "input", "Search products", "TYPE", "blue mug", ("post", "ok")),
    ("field that rejects script typing", 8, "input", "Gift message", "TYPE", "Happy birthday", ("repair", "ok")),
    ("dropdown", 9, "select", "Small", "SELECT", "Large", ("post", "ok")),
    ("dropdown without the option", 9, "select", "Small", "SELECT", "XL", ("pre", "no-such-option")),
    ("typing into a button", 1, "button", "Add to cart", "TYPE", "hello", ("pre", "not-typeable")),
    ("link to a 404 page", 10, "a", "Old offers", "CLICK", "", ("post", "error-page")),
]


async def run_case(env, node, tag, text, act, value):
    await env.reset(PAGE)
    action = {"action": act, "candidate": 0, "value": value}
    info = await env.inspect_element(node)
    pre = precheck(action, {"tag": tag, "text": text}, info)
    if not pre.ok:
        return ("pre", pre.reason)
    web = WebAction(action=act, element_id=node, value=value)
    before = await env.page_signature(node)
    await env.step(web)
    post = postcheck(action, before, await env.page_signature(node, settle_ms=150))
    if post.ok or post.reason not in ("no-effect", "value-not-set", "option-not-selected"):
        return ("post", "ok" if post.ok else post.reason)
    await env.redo_trusted(web)
    post = postcheck(action, before, await env.page_signature(node, settle_ms=150))
    return ("repair", "ok" if post.ok else post.reason)


@pytest.fixture(scope="module")
def results():
    async def go():
        env = BrowserEnvironment(headless=True, max_steps=100)
        try:
            await env.start()
        except Exception as e:  # Chromium build not downloaded
            pytest.skip(f"Chromium not available: {e}")
        try:
            return {c[0]: await run_case(env, *c[1:6]) for c in CASES}
        finally:
            await env.close()
    return asyncio.run(go())


@pytest.mark.parametrize("name,expected", [(c[0], c[6]) for c in CASES])
def test_trap(results, name, expected):
    assert results[name] == expected
