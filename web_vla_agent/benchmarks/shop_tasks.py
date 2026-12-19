"""Tasks and goal checks for the Corner Shop benchmark (Table 4).

Each goal is judged from the shop's own state (cart, coupon, order, page),
never from what the agent says, because the model does not predict STOP.
"""

NAME, ADDRESS = "Sam Lee", "12 Lake Road, Pune"


def _has(state, pid, size=None, qty=None):
    return any(i["id"] == pid and (size is None or i["size"] == size)
               and (qty is None or i["qty"] == qty) for i in state["cart"])


def _ordered(state, pid=None):
    o = state.get("order") or {}
    return (NAME.lower() in (o.get("name") or "").lower()
            and "lake road" in (o.get("address") or "").lower()
            and (pid is None or any(i["id"] == pid for i in o.get("items", []))))


# (id, instruction, start page, setup, goal)
TASKS = [
    ("mug", "Add the Blue Ceramic Mug to the cart",
     "index.html", "", lambda s: _has(s, "mug")),
    ("hoodie_l", "Add a Grey Hoodie in size Large to the cart",
     "index.html", "", lambda s: _has(s, "hoodie", "L")),
    ("tshirt_m", "Add a Black T-shirt in size Medium to the cart",
     "index.html", "", lambda s: _has(s, "tshirt", "M")),
    ("pens_3", "Add 3 Gel Pen Sets to the cart",
     "index.html", "", lambda s: _has(s, "pens", qty=3)),
    ("search_bottle", "Search for water bottle and add it to the cart",
     "index.html", "", lambda s: _has(s, "bottle")),
    ("search_lamp", "Search for lamp and add the Desk Lamp to the cart",
     "index.html", "", lambda s: _has(s, "lamp")),
    ("search_notebook", "Search for notebook and add the Dotted Notebook to the cart",
     "index.html", "", lambda s: _has(s, "notebook")),
    ("coupon", "Open the cart and apply the coupon code SAVE10",
     "index.html", "cart:mug", lambda s: s["coupon"] == "SAVE10"),
    ("remove_lamp", "Open the cart and remove the Desk Lamp",
     "index.html", "cart:mug,lamp", lambda s: _has(s, "mug") and not _has(s, "lamp")),
    ("to_checkout", "Open the cart and proceed to checkout",
     "index.html", "cart:mug", lambda s: s["path"].endswith("/checkout.html")),
    ("place_order", f"Go to the cart, check out and place the order for {NAME}, {ADDRESS}",
     "index.html", "cart:notebook", lambda s: _ordered(s)),
    ("buy_tote", f"Buy the Canvas Tote Bag: add it to the cart, then place the order for {NAME}, {ADDRESS}",
     "index.html", "", lambda s: _ordered(s, "tote")),
]

# Failure modes, one per condition; "clean" and "relabel" have no trap.
CONDITIONS = ["clean", "trusted", "input", "brokenlink", "relabel"]

STATE_JS = """() => {
  const g = k => { try { return JSON.parse(localStorage.getItem('shop_' + k)); } catch (e) { return null; } };
  return { path: location.pathname, cart: g('cart') || [], coupon: g('coupon') || '', order: g('order') };
}"""


def start_url(base, task, condition):
    _, _, page, setup, _ = task
    q = [f"perturb={condition}"] if condition != "clean" else []
    if setup:
        q.append(f"setup={setup}")
    return f"{base}/{page}" + ("?" + "&".join(q) if q else "")
