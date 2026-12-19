"""The Corner Shop benchmark site works, and each trap does what it claims.

Every task is solved with real mouse and keyboard input under every condition,
so a failure in Table 4 is the agent's, not the site's. Needs Playwright's
Chromium; skipped otherwise.
"""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.shop_tasks import ADDRESS, CONDITIONS, NAME, STATE_JS, TASKS, start_url  # noqa: E402
from scripts.shop_benchmark import serve  # noqa: E402

pw = pytest.importorskip("playwright.async_api")

LABELS = {
    "relabel": dict(add="Add to bag", cart="Shopping bag", search="Find", remove="Delete",
                    apply="Redeem code", coupon="Promo code", checkout="Continue to payment",
                    name="Your name", address="Delivery address", place="Confirm purchase",
                    qty="How many", size="Fit", box="Look for products"),
}
DEFAULT = dict(add="Add to cart", cart="Shopping cart", search="Search", remove="Remove",
               apply="Apply coupon", coupon="Coupon code", checkout="Proceed to checkout",
               name="Full name", address="Address", place="Place order",
               qty="Quantity", size="Size", box="Search products")


async def solve(page, task_id, L):
    """A scripted solution using only real clicks and key presses."""
    async def view(name):
        await page.get_by_role("link", name=name, exact=True).click()

    async def type_into(label, text):
        box = page.get_by_label(label).first
        await box.click()
        await page.keyboard.press("Control+A")
        await page.keyboard.type(text)

    async def search(q):
        await type_into(L["box"], q)
        await page.get_by_role("button", name=L["search"], exact=True).click()

    async def to_cart():  # the footer link works under every condition
        await page.locator("footer a").click()

    async def order():
        await to_cart()
        await page.get_by_role("button", name=L["checkout"]).click()
        await type_into(L["name"], NAME)
        await type_into(L["address"], ADDRESS)
        await page.get_by_role("button", name=L["place"]).click()

    add = lambda: page.get_by_role("button", name=L["add"]).click()  # noqa: E731
    if task_id == "mug":
        await view("Blue Ceramic Mug"); await add()
    elif task_id in ("hoodie_l", "tshirt_m"):
        await view("Grey Hoodie" if task_id == "hoodie_l" else "Black T-shirt")
        await page.get_by_label(L["size"]).select_option(label="Large" if task_id == "hoodie_l" else "Medium")
        await add()
    elif task_id == "pens_3":
        await view("Gel Pen Set"); await type_into(L["qty"], "3"); await add()
    elif task_id.startswith("search_"):
        q, name = {"search_bottle": ("water bottle", "Steel Water Bottle"), "search_lamp": ("lamp", "Desk Lamp"),
                   "search_notebook": ("notebook", "Dotted Notebook")}[task_id]
        await search(q); await view(name); await add()
    elif task_id == "coupon":
        await to_cart(); await type_into(L["coupon"], "SAVE10")
        await page.get_by_role("button", name=L["apply"]).click()
    elif task_id == "remove_lamp":
        await to_cart(); await page.get_by_role("button", name=L["remove"] + " Desk Lamp").click()
    elif task_id == "to_checkout":
        await to_cart(); await page.get_by_role("button", name=L["checkout"]).click()
    elif task_id == "place_order":
        await order()
    elif task_id == "buy_tote":
        await view("Canvas Tote Bag"); await add(); await order()
    await page.wait_for_timeout(150)


def run(coro_fn):
    async def go():
        server, base = serve()
        async with pw.async_playwright() as p:
            try:
                browser = await p.chromium.launch(headless=True)
            except Exception as e:  # browser not installed
                pytest.skip(f"Chromium not available: {e}")
            try:
                return await coro_fn(browser, base)
            finally:
                await browser.close()
                server.shutdown()
    return asyncio.run(go())


@pytest.mark.parametrize("condition", CONDITIONS)
def test_every_task_is_solvable_with_real_input(condition):
    async def go(browser, base):
        failed, errors = [], []
        for task in TASKS:
            ctx = await browser.new_context()
            page = await ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            await page.goto(start_url(base, task, condition))
            assert not task[4](await page.evaluate(STATE_JS)), f"{task[0]} starts already done"
            await solve(page, task[0], LABELS.get(condition, DEFAULT))
            if not task[4](await page.evaluate(STATE_JS)):
                failed.append(task[0])
            await ctx.close()
        return failed, errors
    failed, errors = run(go)
    assert failed == [] and errors == []


def test_traps_block_script_events_and_the_stale_link_404s():
    async def go(browser, base):
        out = {}
        mug = TASKS[0]
        for cond in ("clean", "trusted"):
            ctx = await browser.new_context(); page = await ctx.new_page()
            await page.goto(start_url(base, mug, cond).replace("index.html", "product.html") + "&id=mug"
                            if cond != "clean" else f"{base}/product.html?id=mug")
            await page.evaluate("[...document.querySelectorAll('button')].find(b => b.textContent === 'Add to cart').click()")
            out[cond + "_script_click"] = len((await page.evaluate(STATE_JS))["cart"])
            await ctx.close()
        for cond in ("clean", "input"):
            ctx = await browser.new_context(); page = await ctx.new_page()
            await page.goto(f"{base}/index.html" + ("?perturb=input" if cond == "input" else ""))
            out[cond + "_script_typing"] = await page.evaluate("""() => {
                const el = document.querySelector('header input');
                el.value = 'lamp'; el.dispatchEvent(new Event('input', {bubbles: true}));
                return el.value; }""")
            await ctx.close()
        ctx = await browser.new_context(); page = await ctx.new_page()
        await page.goto(f"{base}/index.html?perturb=brokenlink")
        await page.locator("header .cartlink").click()
        out["header_link_title"] = await page.title()
        await ctx.close()
        return out
    out = run(go)
    assert out == {"clean_script_click": 1, "trusted_script_click": 0,
                   "clean_script_typing": "lamp", "input_script_typing": "",
                   "header_link_title": "404 Not Found"}
