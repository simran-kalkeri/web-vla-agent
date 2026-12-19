/* Corner Shop: a small multi-page test shop for the live agent benchmark (Table 4).

   State (cart, coupon, order) lives in localStorage; window.shopState() returns
   it so the benchmark can check whether a task's goal was reached.

   Start-URL options, kept for the whole session:
     ?setup=cart:mug,lamp   put items in the cart first
     ?perturb=NAME          one failure mode that script-driven agents meet on real sites:
       trusted     main buttons ignore synthetic (script) clicks, as with isTrusted checks
       input       text fields ignore synthetic typing, like React-style controlled inputs
       brokenlink  the header's Cart link is stale and leads to a 404; the footer one works
       relabel     same shop, reworded labels ("Add to bag"); no trap, a control
*/
(function () {
  "use strict";
  const CATALOG = [
    { id: "mug", name: "Blue Ceramic Mug", price: 12 },
    { id: "hoodie", name: "Grey Hoodie", price: 35, sizes: ["S", "M", "L"] },
    { id: "bottle", name: "Steel Water Bottle", price: 18 },
    { id: "notebook", name: "Dotted Notebook", price: 9 },
    { id: "tote", name: "Canvas Tote Bag", price: 15 },
    { id: "tshirt", name: "Black T-shirt", price: 20, sizes: ["S", "M", "L"] },
    { id: "lamp", name: "Desk Lamp", price: 40 },
    { id: "pens", name: "Gel Pen Set", price: 7 },
  ];
  const SIZE_NAMES = { S: "Small", M: "Medium", L: "Large" };
  const params = new URLSearchParams(location.search);
  const page = document.body.dataset.page;

  // ---- session options ----
  if (params.has("perturb")) sessionStorage.setItem("perturb", params.get("perturb"));
  const perturb = sessionStorage.getItem("perturb") || "";
  if (params.has("setup") && !sessionStorage.getItem("setupDone")) {
    const m = /^cart:(.*)$/.exec(params.get("setup"));
    if (m) save("cart", m[1].split(",").filter(Boolean).map(id => ({ id: id, size: "", qty: 1 })));
    sessionStorage.setItem("setupDone", "1");
  }

  const L = perturb === "relabel" ? {
    search: "Find", add: "Add to bag", cart: "Bag", remove: "Delete",
    apply: "Redeem code", coupon: "Promo code", checkout: "Continue to payment",
    name: "Your name", address: "Delivery address", place: "Confirm purchase",
    qty: "How many", size: "Fit", footerCart: "Shopping bag", searchBox: "Look for products",
  } : {
    search: "Search", add: "Add to cart", cart: "Cart", remove: "Remove",
    apply: "Apply coupon", coupon: "Coupon code", checkout: "Proceed to checkout",
    name: "Full name", address: "Address", place: "Place order",
    qty: "Quantity", size: "Size", footerCart: "Shopping cart", searchBox: "Search products",
  };

  // ---- state ----
  function load(k, d) { try { return JSON.parse(localStorage.getItem("shop_" + k)) ?? d; } catch (e) { return d; } }
  function save(k, v) { localStorage.setItem("shop_" + k, JSON.stringify(v)); }
  const product = id => CATALOG.find(p => p.id === id);
  window.shopState = () => ({
    page: page, product: params.get("id"), query: params.get("q"),
    cart: load("cart", []), coupon: load("coupon", ""), order: load("order", null), perturb: perturb,
  });

  // ---- building blocks ----
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") el.textContent = v; else el.setAttribute(k, v);
    }
    kids.forEach(k => el.append(k));
    return el;
  }
  // A main action button. Under "trusted", script clicks do nothing.
  function button(label, onClick) {
    const b = h("button", { type: "button", text: label });
    b.addEventListener("click", e => {
      if (perturb === "trusted" && !e.isTrusted) return;
      onClick(e);
    });
    return b;
  }
  // A text field whose value the page tracks itself. Under "input", only real
  // key presses update it, and other changes are reverted, as in React.
  function field(attrs, initial) {
    const el = h("input", attrs);
    el.value = initial || "";
    let value = el.value;
    el.addEventListener("input", e => {
      if (perturb === "input" && !e.isTrusted) { el.value = value; return; }
      value = el.value;
    });
    el.read = () => (perturb === "input" ? value : el.value);
    return el;
  }
  function note(text) { const n = h("p", { class: "note", role: "status", text: text }); return n; }
  function card(p) {
    return h("div", { class: "card" }, h("h3", {}, h("a", { href: "product.html?id=" + p.id, text: p.name })),
      h("p", { text: "$" + p.price }));
  }
  const cartCount = () => load("cart", []).reduce((n, i) => n + i.qty, 0);

  // ---- layout ----
  const app = document.getElementById("app");
  const search = field({ type: "text", placeholder: L.searchBox, "aria-label": L.searchBox }, params.get("q") || "");
  const header = h("header", {},
    h("a", { href: "index.html", class: "logo", text: "Corner Shop" }),
    search,
    button(L.search, () => { location.href = "search.html?q=" + encodeURIComponent(search.read()); }),
    h("a", { href: perturb === "brokenlink" ? "cart-old.html" : "cart.html", class: "cartlink",
             text: L.cart + " (" + cartCount() + ")" }));
  const main = h("main", {});
  const footer = h("footer", {}, h("a", { href: "cart.html", text: L.footerCart }),
    h("span", { text: "Corner Shop, a test site for web agents." }));
  app.append(header, main, footer);

  // ---- pages ----
  if (page === "index") {
    main.append(h("h1", { text: "All products" }), h("div", { class: "grid" }, ...CATALOG.map(card)));
  }

  if (page === "search") {
    const q = (params.get("q") || "").toLowerCase().trim();
    const hits = CATALOG.filter(p => q && p.name.toLowerCase().includes(q));
    main.append(h("h1", { text: "Results for “" + (params.get("q") || "") + "”" }),
      hits.length ? h("div", { class: "grid" }, ...hits.map(card)) : h("p", { text: "No products found." }));
  }

  if (page === "product") {
    const p = product(params.get("id"));
    if (!p) { main.append(h("h1", { text: "Product not found" })); return; }
    const msg = note("");
    const qty = field({ type: "number", min: "1", "aria-label": L.qty }, "1");
    const size = p.sizes ? h("select", { "aria-label": L.size },
      ...p.sizes.map(s => h("option", { value: s, text: SIZE_NAMES[s] }))) : null;
    main.append(h("h1", { text: p.name }), h("p", { class: "price", text: "$" + p.price }));
    if (size) main.append(h("label", { text: L.size + " " }, size));
    main.append(h("label", { text: L.qty + " " }, qty),
      button(L.add, () => {
        const n = Math.max(1, parseInt(qty.read(), 10) || 1);
        const cart = load("cart", []);
        cart.push({ id: p.id, size: size ? size.value : "", qty: n });
        save("cart", cart);
        msg.textContent = "Added " + n + " × " + p.name + (size ? " (" + SIZE_NAMES[size.value] + ")" : "") + ".";
        header.querySelector(".cartlink").textContent = L.cart + " (" + cartCount() + ")";
      }), msg);
  }

  if (page === "cart") {
    const cart = load("cart", []);
    const msg = note(load("coupon", "") ? "Coupon " + load("coupon", "") + " applied." : "");
    main.append(h("h1", { text: L.cart }));
    if (!cart.length) main.append(h("p", { text: "Your cart is empty." }));
    cart.forEach((item, i) => {
      const p = product(item.id);
      main.append(h("div", { class: "row" },
        h("span", { text: p.name + (item.size ? " (" + SIZE_NAMES[item.size] + ")" : "") + " × " + item.qty }),
        button(L.remove + " " + p.name, () => {
          const c = load("cart", []); c.splice(i, 1); save("cart", c); location.reload();
        })));
    });
    const total = cart.reduce((s, i) => s + product(i.id).price * i.qty, 0);
    const code = field({ type: "text", placeholder: L.coupon, "aria-label": L.coupon }, "");
    main.append(h("p", { class: "total", text: "Total: $" + total }),
      h("div", { class: "row" }, code, button(L.apply, () => {
        if (code.read().trim().toUpperCase() === "SAVE10") { save("coupon", "SAVE10"); msg.textContent = "Coupon SAVE10 applied."; }
        else msg.textContent = "That code is not valid.";
      })), msg,
      button(L.checkout, () => { if (load("cart", []).length) location.href = "checkout.html"; }));
  }

  if (page === "checkout") {
    const msg = note("");
    const name = field({ type: "text", placeholder: L.name, "aria-label": L.name }, "");
    const addr = field({ type: "text", placeholder: L.address, "aria-label": L.address }, "");
    main.append(h("h1", { text: "Checkout" }), name, addr, button(L.place, () => {
      if (!name.read().trim() || !addr.read().trim()) { msg.textContent = "Please fill in your name and address."; return; }
      save("order", { name: name.read().trim(), address: addr.read().trim(), items: load("cart", []), coupon: load("coupon", "") });
      location.href = "done.html";
    }), msg);
  }

  if (page === "done") {
    const o = load("order", null);
    main.append(h("h1", { text: o ? "Thank you, " + o.name + ". Your order is placed." : "No order yet." }));
  }
})();
