"""Checks around live actions (inference/action_checks.py) and the agent's recovery."""
import asyncio
import json
import math
import re

from environment.playwright_env import BrowserState
from inference.action_checks import postcheck, precheck
from inference.run_agent import VLAAgent
from utils.config import load_config

OK_INFO = {"found": True, "tag": "button", "text": "Checkout", "visible": True, "covered": False,
           "disabled": False, "editable": False, "options": []}
CLICK = {"action": "CLICK", "candidate": 0}


def sig(**kw):
    base = {"url": "http://shop.test/cart", "title": "Cart", "text_hash": 1, "html_len": 100,
            "n_elements": 50, "active": "body#@", "dialogs": 0, "target": None}
    base.update(kw)
    return base


# ── precheck ────────────────────────────────────────────────

def test_precheck_passes_a_clickable_button():
    assert precheck(CLICK, {"tag": "button", "text": "Checkout"}, OK_INFO).ok


def test_precheck_catches_each_problem():
    cand = {"tag": "button", "text": "Checkout"}
    cases = {
        "missing": {"found": False},
        "changed": {**OK_INFO, "tag": "a"},
        "hidden": {**OK_INFO, "visible": False},
        "disabled": {**OK_INFO, "disabled": True},
        "covered": {**OK_INFO, "covered": True, "covered_by": "div#cookie-banner"},
    }
    for reason, info in cases.items():
        assert precheck(CLICK, cand, info).reason == reason
    # different text at the same node id means the page shifted under us
    assert precheck(CLICK, cand, {**OK_INFO, "text": "Remove item"}).reason == "changed"


def test_precheck_matches_a_field_by_its_placeholder():
    info = {**OK_INFO, "tag": "input", "text": "Search products", "editable": True}
    cand = {"tag": "input", "text": "Search products"}
    assert precheck({"action": "TYPE", "candidate": 0, "value": "mug"}, cand, info).ok


def test_precheck_checks_the_element_kind():
    assert precheck({"action": "TYPE", "value": "x"}, {"tag": "button"}, OK_INFO).reason == "not-typeable"
    sel = {**OK_INFO, "tag": "select", "options": [{"text": "Small", "value": "s"}, {"text": "Large", "value": "l"}]}
    assert precheck({"action": "SELECT", "value": "large"}, {"tag": "select"}, sel).ok
    assert precheck({"action": "SELECT", "value": "XL"}, {"tag": "select"}, sel).reason == "no-such-option"
    assert precheck({"action": "SELECT", "value": "Small"}, {"tag": "button"}, OK_INFO).reason == "not-select"


# ── postcheck ───────────────────────────────────────────────

def test_click_counts_when_anything_on_the_page_changes():
    assert postcheck(CLICK, sig(), sig(url="http://shop.test/checkout")).ok
    assert postcheck(CLICK, sig(), sig(dialogs=1)).ok
    assert postcheck(CLICK, sig(), sig(text_hash=2)).ok
    t0 = {"tag": "input", "checked": False}
    assert postcheck(CLICK, sig(target=t0), sig(target={"tag": "input", "checked": True})).ok
    assert postcheck(CLICK, sig(target=t0), sig(target=t0)).reason == "no-effect"


def test_focus_alone_counts_only_for_fields_or_elsewhere():
    btn = {"tag": "button", "is_active": False}
    focused_btn = {"tag": "button", "is_active": True}
    # a real click focuses the button itself: not evidence the click did anything
    assert postcheck(CLICK, sig(target=btn), sig(active="button#x@", target=focused_btn)).reason == "no-effect"
    # clicking into a text field: focus is the point
    field = {"tag": "input", "is_active": True}
    assert postcheck(CLICK, sig(target={"tag": "input", "is_active": False}),
                     sig(active="input#q@", target=field)).ok
    # focus moved to some other element (a dialog's field)
    assert postcheck(CLICK, sig(target=btn), sig(active="input#email@", target=btn)).ok


def test_error_page_is_flagged():
    r = postcheck(CLICK, sig(), sig(url="http://shop.test/x", title="404 Not Found"))
    assert r.reason == "error-page"


def test_type_and_select_read_back_the_field():
    typ = {"action": "TYPE", "value": "Blue mug"}
    assert postcheck(typ, sig(), sig(target={"tag": "input", "value": "blue  mug"})).ok
    assert postcheck(typ, sig(), sig(target={"tag": "input", "value": ""})).reason == "value-not-set"
    sel = {"action": "SELECT", "value": "Large"}
    assert postcheck(sel, sig(), sig(target={"tag": "select", "selected_text": "Large", "value": "l"})).ok
    assert postcheck(sel, sig(), sig(target={"tag": "select", "selected_text": "Small",
                                             "value": "s"})).reason == "option-not-selected"


# ── agent recovery with a scripted page and model ───────────

class FakeModel:
    """Picks the first element in `prefer` that is in the prompt's candidate list.
    The first answer has confidence `conf`, later ones `later_conf`."""

    def __init__(self, prefer, conf=0.99, first=None, later_conf=0.99):
        self.prefer, self.conf, self.first, self.calls = prefer, conf, first, 0
        self.later_conf = later_conf

    def generate(self, messages, image=None, **kw):
        text = messages[-1]["content"][-1]["text"]
        listed = dict((t, int(i)) for i, t in re.findall(r'\[(\d+)\] \w+ "([^"]*)"', text))
        self.calls += 1
        want = self.first if (self.first and self.calls == 1) else self.prefer
        name = next(n for n in want if n in listed)
        conf = self.conf if self.calls == 1 else self.later_conf
        return {"text": json.dumps({"action": "CLICK", "candidate": listed[name]}),
                "avg_log_prob": math.log(conf)}


class FakePage:
    """Elements by node id; `effect` = ids whose script click changes the page,
    `trusted` = ids that only respond to a real mouse click."""

    def __init__(self, elements, effect=(), trusted=(), covered=()):
        self.elements, self.effect, self.trusted, self.covered = elements, set(effect), set(trusted), set(covered)
        self.version, self.clicked, self.trusted_clicked = 0, [], []

    def state(self):
        return BrowserState(url="http://shop.test", page_title="Shop", dom_elements=[
            {"node_id": i, "tag": "button", "text": t, "attributes": {}, "is_interactable": True}
            for i, t in self.elements.items()])

    async def inspect_element(self, i):
        return {**OK_INFO, "text": self.elements[i], "covered": i in self.covered}

    async def page_signature(self, i=-1, settle_ms=0):
        return sig(text_hash=self.version)

    async def step(self, a):
        self.clicked.append(a.element_id)
        if a.element_id in self.effect:
            self.version += 1
        return self.state()

    async def redo_trusted(self, a):
        self.trusted_clicked.append(a.element_id)
        if a.element_id in self.trusted:
            self.version += 1
        return True

    async def extract_state(self):
        return self.state()

    async def go_back(self):
        pass

    async def dismiss_overlay(self):
        self.covered -= self.escapable

    escapable = set()


def run_step(page, model, revote_below=0.0, agent_out=None):
    cfg = load_config()
    cfg.checks.revote_below = revote_below
    agent = VLAAgent(config=cfg, use_mock=True)
    agent.model, agent.env = model, page
    st = page.state()
    if agent_out is not None:
        agent_out.append(agent)

    async def go():
        cands = agent._build_candidates_from_state(st, task="check out", verbose=False)
        res = await agent._generate_action(st, "check out", cands, verbose=False)
        new_state, log, action = await agent._execute_checked(st, "check out", cands, res["action"])
        return res, new_state, log
    return asyncio.run(go())


ELEMENTS = {1: "Checkout", 2: "Close banner", 3: "Proceed to payment"}


def test_covered_element_is_tried_then_the_next_choice():
    page = FakePage(ELEMENTS, effect={2}, covered={1})
    _, new_state, log = run_step(page, FakeModel(["Checkout", "Close banner"]))
    # still covered after Escape: tried anyway, had no effect, so re-grounded
    assert page.clicked == [1, 2] and new_state is not None
    assert log[0]["pre"]["reason"] == "covered" and log[0]["repair"]["reason"] == "no-effect"
    assert log[1]["post"]["ok"]


def test_covered_element_that_still_works_is_used():
    page = FakePage(ELEMENTS, effect={1}, covered={1})
    _, new_state, log = run_step(page, FakeModel(["Checkout"]))
    assert page.clicked == [1] and log[0]["post"]["ok"] and len(log) == 1


def test_dead_button_is_retried_with_a_real_click_then_dropped():
    page = FakePage(ELEMENTS, effect={3})
    _, new_state, log = run_step(page, FakeModel(["Checkout", "Proceed to payment"]))
    assert page.clicked == [1, 3] and page.trusted_clicked == [1]
    assert log[0]["repair"]["reason"] == "no-effect" and new_state is not None


def test_real_click_repairs_a_button_that_ignores_script_clicks():
    page = FakePage(ELEMENTS, trusted={1})
    _, new_state, log = run_step(page, FakeModel(["Checkout"]))
    assert page.clicked == [1] and log[0]["repair"]["ok"] and len(log) == 1


def test_gives_up_after_max_retries():
    page = FakePage(ELEMENTS)        # nothing responds
    _, new_state, log = run_step(page, FakeModel(["Checkout", "Close banner", "Proceed to payment"]))
    assert new_state is None and len(log) == 3


def test_low_confidence_answer_is_re_voted():
    page = FakePage(ELEMENTS, effect={1, 3})
    model = FakeModel(["Checkout"], conf=0.6, first=["Proceed to payment"])
    res, _, _ = run_step(page, model, revote_below=0.95)
    assert res["revoted"] and model.calls == 5 and page.clicked == [1]


def test_confident_answer_is_not_re_voted():
    page = FakePage(ELEMENTS, effect={3})
    model = FakeModel(["Checkout"], conf=0.99, first=["Proceed to payment"])
    res, _, _ = run_step(page, model, revote_below=0.95)
    assert not res["revoted"] and model.calls == 1 and page.clicked == [3]


def test_unsure_re_ground_stops_instead_of_clicking_something_else():
    page = FakePage(ELEMENTS, effect={2, 3})
    _, new_state, log = run_step(page, FakeModel(["Checkout", "Proceed to payment"], later_conf=0.6))
    assert new_state is None and page.clicked == [1]
    assert log[0]["repair"]["reason"] == "no-effect" and "unsure" in log[-1]["stop"]
    assert "no-effect" in VLAAgent._describe_checks(log)


def test_escape_clears_an_overlay_before_giving_up_on_the_element():
    page = FakePage(ELEMENTS, effect={1}, covered={1})
    page.escapable = {1}
    _, new_state, log = run_step(page, FakeModel(["Checkout"]))
    assert page.clicked == [1] and log[0]["escape"]["ok"] and log[0]["post"]["ok"]


def test_repeating_a_finished_click_is_not_a_failure():
    page = FakePage(ELEMENTS, effect=set(), trusted=set())
    cfg = load_config()
    cfg.checks.revote_below = 0.0
    agent = VLAAgent(config=cfg, use_mock=True)
    agent.model, agent.env = FakeModel(["Checkout", "Close banner"]), page
    agent._last_done = (1, "CLICK", "")      # "Checkout" was just clicked successfully
    st = page.state()

    async def go():
        cands = agent._build_candidates_from_state(st, task="check out", verbose=False)
        res = await agent._generate_action(st, "check out", cands, verbose=False)
        return await agent._execute_checked(st, "check out", cands, res["action"])
    new_state, log, _ = asyncio.run(go())
    assert new_state is not None and log[0].get("repeat") and page.clicked == [1]


def test_failed_elements_are_remembered_for_the_task():
    page = FakePage(ELEMENTS, effect={2})
    agents = []
    run_step(page, FakeModel(["Checkout", "Close banner"]), agent_out=agents)
    assert agents[0]._failed == {("http://shop.test", "checkout")}


def test_unreadable_answer_before_a_repeated_action_does_not_crash():
    page = FakePage(ELEMENTS, effect={1})
    cfg = load_config()
    cfg.checks.enabled = False
    agent = VLAAgent(config=cfg, use_mock=True)
    agent.env, agent.output_dir = page, None
    click = {"action": "CLICK", "candidate": 0}
    answers = iter([None, click, click, click])     # None = the model's text was not valid JSON

    async def answer(*a, **k):
        return {"action": next(answers), "confidence": 0.9}

    async def reset(url):
        return page.state()

    async def no(*a):
        return False
    page.reset, agent._generate_action = reset, answer
    agent._auto_scroll_fallback = agent._handle_captcha_if_needed = no
    result = asyncio.run(agent._run_loop("http://shop.test", "check out", 6, 0.0, [], None))
    assert result["success"] and len(result["steps"]) == 4
