"""Scoring logic of scripts/make_table3.py on hand-made rows."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "make_table3", Path(__file__).resolve().parents[1] / "scripts" / "make_table3.py")
t3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t3)


def ans(node, conf=0.9, action="CLICK", value=""):
    return {"node": node, "action": action, "value": value, "conf": conf}


def row(passes, shortlist=None, gt=1, gt_action="CLICK", gt_value=""):
    return {"gt_node": gt, "gt_action": gt_action, "gt_value": gt_value,
            "passes": passes, "shortlist": shortlist}


def test_step_needs_element_action_and_value():
    r = row([ans(1)], gt_action="TYPE", gt_value="Paris")
    assert t3.step_ok(ans(1, action="TYPE", value="PARIS"), r)
    assert not t3.step_ok(ans(1, action="CLICK"), r)
    assert not t3.step_ok(ans(2, action="TYPE", value="Paris"), r)
    assert t3.elem_ok(ans(1, action="CLICK"), r)


def test_vote_takes_majority_then_confidence():
    assert t3.vote([ans(2), ans(1), ans(1)])["node"] == 1
    # one vote each: the more confident answer wins
    assert t3.vote([ans(2, conf=0.5), ans(3, conf=0.8)])["node"] == 3


def test_gating_only_touches_least_confident_steps():
    rows = [
        # confident and right: must stay as pass 0
        row([ans(1, conf=0.99), ans(2), ans(2)], shortlist=ans(2)),
        # unsure and wrong: re-grounding fixes it
        row([ans(5, conf=0.30), ans(1), ans(1)], shortlist=ans(1)),
    ]
    s = t3.strategies(rows, quantiles=(0.5,))
    answers, extra = s["shortlist, 50% least confident"]
    assert [a["node"] for a in answers] == [1, 1]
    assert extra == [0, 3]
    # without gating, the confident step is broken by the shortlist
    assert [a["node"] for a in s["shortlist (all steps)"][0]] == [2, 1]


def test_shortlist_falls_back_to_vote_when_passes_agree():
    rows = [row([ans(1), ans(1)], shortlist=None)]
    answers, extra = t3.strategies(rows, quantiles=())["shortlist (all steps)"]
    assert answers[0]["node"] == 1 and extra == [1]
