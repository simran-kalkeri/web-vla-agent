"""
Build Table 3 (self-correcting grounding) from scripts/reground_eval.py output.

Strategies, all scored on the same steps:
  single              pass 0 only (the Table 1 setting)
  vote                majority answer over all passes (ties: higher total confidence)
  shortlist           if the passes disagree on the element, the answer from the
                      shortlist prompt; otherwise the vote
  gated <q> <method>  re-ground only the q least-confident steps (by pass-0
                      confidence, ranked within the split); keep pass 0 elsewhere

Mind2Web convention as in Table 1: steps whose correct element is missing from
the candidates count as failures, so accuracies use all sampled steps.

    python scripts/make_table3.py [--dir results/table3] [--boot 2000]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

SPLITS = [("test_task", "Cross-Task"), ("test_website", "Cross-Website"), ("test_domain", "Cross-Domain")]


def key(a):
    return (a["node"], a["action"], a["value"].lower())


def step_ok(a, row):
    if a is None:
        return False
    value_ok = a["value"].lower() == row["gt_value"].lower() if row["gt_value"] else True
    return a["node"] == row["gt_node"] and a["action"] == row["gt_action"] and value_ok


def elem_ok(a, row):
    return a is not None and a["node"] == row["gt_node"]


def vote(passes):
    score = defaultdict(lambda: [0, 0.0, 99])
    for i, a in enumerate(passes):
        s = score[key(a)]
        s[0] += 1
        s[1] += a["conf"]
        s[2] = min(s[2], i)
    best = max(score, key=lambda k: (score[k][0], score[k][1], -score[k][2]))
    return next(a for a in passes if key(a) == best)


def strategies(rows, quantiles=(0.25, 0.5)):
    """Return {name: (answers per row, extra calls per row)}."""
    P = len(rows[0]["passes"]) - 1
    single = [r["passes"][0] for r in rows]
    voted = [vote(r["passes"]) for r in rows]
    short = [r["shortlist"] if r["shortlist"] is not None else v for r, v in zip(rows, voted)]
    cost_full = [P + (1 if r["shortlist"] is not None else 0) for r in rows]
    out = {
        "single": (single, [0] * len(rows)),
        "vote (all steps)": (voted, [P] * len(rows)),
        "shortlist (all steps)": (short, cost_full),
    }
    order = sorted(range(len(rows)), key=lambda i: rows[i]["passes"][0]["conf"])
    for q in quantiles:
        low = set(order[: round(q * len(rows))])
        for name, ans, cost in (("vote", voted, [P] * len(rows)), ("shortlist", short, cost_full)):
            out[f"{name}, {int(q * 100)}% least confident"] = (
                [ans[i] if i in low else single[i] for i in range(len(rows))],
                [cost[i] if i in low else 0 for i in range(len(rows))],
            )
    return out


def auroc(scores, labels):
    pos = [x for x, l in zip(scores, labels) if l]
    neg = [x for x, l in zip(scores, labels) if not l]
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def signals(rows):
    """How well each signal separates right from wrong steps: one-call confidence
    (for the single answer) vs how many of the passes agree (for the vote)."""
    voted = [vote(r["passes"]) for r in rows]
    agree = [sum(key(p) == key(v) for p in r["passes"]) for r, v in zip(rows, voted)]
    ok_v = [step_ok(v, r) for v, r in zip(voted, rows)]
    ok_0 = [step_ok(r["passes"][0], r) for r in rows]
    conf = [r["passes"][0]["conf"] for r in rows]
    k = sum(1 for g in agree if g == len(rows[0]["passes"]))
    top = sorted(range(len(rows)), key=lambda i: -conf[i])[:k]
    return {
        "auroc_single_confidence": auroc(conf, ok_0),
        "auroc_vote_agreement": auroc(agree, ok_v),
        "unanimous_steps": k,
        "step_success_when_unanimous": sum(o for o, g in zip(ok_v, agree) if g == len(rows[0]["passes"])) / k,
        "step_success_most_confident_same_count": sum(ok_0[i] for i in top) / k,
    }


def boot_ci(diffs, n_total, boot, seed=0):
    """Paired bootstrap CI of the mean difference over all sampled steps (missing steps = 0)."""
    vals = list(diffs) + [0] * (n_total - len(diffs))
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(vals) for _ in vals) / n_total for _ in range(boot))
    return means[int(0.025 * boot)], means[int(0.975 * boot)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/table3")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    d = Path(args.dir)

    summary = {}
    for split, label in SPLITS:
        f = d / f"{split}.jsonl"
        if not f.exists():
            continue
        rows = sorted((json.loads(l) for l in open(f, encoding="utf-8") if l.strip()), key=lambda r: r["index"])
        meta = json.load(open(d / f"{split}.meta.json", encoding="utf-8"))
        n = meta["sampled"]
        base = [step_ok(a, r) for a, r in zip([r["passes"][0] for r in rows], rows)]
        res = {}
        for name, (ans, extra) in strategies(rows).items():
            ok = [step_ok(a, r) for a, r in zip(ans, rows)]
            el = [elem_ok(a, r) for a, r in zip(ans, rows)]
            diffs = [int(o) - int(b) for o, b in zip(ok, base)]
            lo, hi = boot_ci(diffs, n, args.boot)
            res[name] = {
                "element": sum(el) / n, "step": sum(ok) / n,
                "gain": sum(diffs) / n, "gain_ci95": [lo, hi],
                "fixed": sum(1 for o, b in zip(ok, base) if o and not b),
                "broken": sum(1 for o, b in zip(ok, base) if b and not o),
                "calls_per_step": 1 + sum(extra) / len(rows),
            }
        agree = [r for r in rows if len({a["node"] for a in r["passes"]}) == 1]
        split_ = [r for r in rows if len({a["node"] for a in r["passes"]}) > 1]
        acc0 = lambda rs: sum(elem_ok(r["passes"][0], r) for r in rs) / max(1, len(rs))
        agreement = {
            "all_passes_agree": len(agree), "element_acc_when_agree": acc0(agree),
            "passes_disagree": len(split_), "element_acc_when_disagree": acc0(split_),
            "target_among_picks_when_disagree": sum(
                1 for r in split_ if r["gt_node"] in {a["node"] for a in r["passes"]}),
        }
        summary[split] = {"label": label, "sampled": n, "evaluated": len(rows),
                          "agreement": agreement, "signals": signals(rows), "strategies": res}

    json.dump(summary, open(d / "table3.json", "w", encoding="utf-8"), indent=2)

    names = list(next(iter(summary.values()))["strategies"])
    head = "| Strategy | Model calls / step | " + " | ".join(
        f"{v['label']}<br>step success (gain)" for v in summary.values()) + " |"
    print(head)
    print("|---|---|" + "---|" * len(summary))
    for name in names:
        calls = sum(v["strategies"][name]["calls_per_step"] for v in summary.values()) / len(summary)
        cells = []
        for v in summary.values():
            s = v["strategies"][name]
            if name == "single":
                cells.append(f"{100 * s['step']:.1f}")
            else:
                lo, hi = s["gain_ci95"]
                cells.append(f"{100 * s['step']:.1f} ({100 * s['gain']:+.1f}, {100 * lo:+.1f} to {100 * hi:+.1f})")
        print(f"| {name} | {calls:.2f} | " + " | ".join(cells) + " |")
    print()
    for v in summary.values():
        fb = ", ".join(f"{k}: +{s['fixed']}/-{s['broken']}" for k, s in v["strategies"].items() if k != "single")
        print(f"{v['label']} ({v['evaluated']}/{v['sampled']} evaluated) fixed/broken: {fb}")
    print()
    print("| Split | All 5 passes pick the same element | Element accuracy then | Passes disagree | Element accuracy then | Right element among the picks |")
    print("|---|---|---|---|---|---|")
    for v in summary.values():
        a = v["agreement"]
        print(f"| {v['label']} | {a['all_passes_agree']} | {100 * a['element_acc_when_agree']:.1f}% | "
              f"{a['passes_disagree']} | {100 * a['element_acc_when_disagree']:.1f}% | "
              f"{a['target_among_picks_when_disagree']} / {a['passes_disagree']} |")
    print()
    print("| Split | AUROC, one-call confidence | AUROC, vote agreement | Unanimous steps | Step success: unanimous | Step success: same number of most confident single answers |")
    print("|---|---|---|---|---|---|")
    for v in summary.values():
        g = v["signals"]
        print(f"| {v['label']} | {g['auroc_single_confidence']:.2f} | {g['auroc_vote_agreement']:.2f} | {g['unanimous_steps']} | "
              f"{100 * g['step_success_when_unanimous']:.1f}% | {100 * g['step_success_most_confident_same_count']:.1f}% |")


if __name__ == "__main__":
    main()
