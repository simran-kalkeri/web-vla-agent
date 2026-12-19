#!/usr/bin/env python3
"""Build Table 4 from results/table4/episodes.jsonl (scripts/shop_benchmark.py).

Task success (%) per condition and agent, with paired comparisons against
the agent without checks: every (task, seed) is run by all four agents, so
the test counts pairs where exactly one of the two succeeded (exact sign
test), and the 95% interval comes from a paired bootstrap over those pairs.
Seeds of one task are not independent, so the overall gain also gets an
interval from resampling whole tasks; that is the one quoted in the README.

    python scripts/make_table4.py [--episodes ...] [--out results/table4/table4.json]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from math import comb
from pathlib import Path

ARMS = ["none", "vote", "checks", "both"]
ARM_NAMES = {"none": "No checks", "vote": "Vote only", "checks": "Action checks only", "both": "Both"}
COND_NAMES = {"clean": "Clean", "trusted": "Script clicks ignored", "input": "Script typing ignored",
              "brokenlink": "Stale link to a 404", "relabel": "Reworded labels"}


def sign_test(wins, losses):
    """Two-sided exact sign test on discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(rows_a, rows_b, n_boot=10000, seed=0):
    keys = sorted(set(rows_a) & set(rows_b))
    diffs = [rows_b[k] - rows_a[k] for k in keys]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    wins, losses = diffs.count(1), diffs.count(-1)
    return {"n": len(keys), "diff": 100 * sum(diffs) / len(diffs),
            "ci": [100 * boots[int(0.025 * n_boot)], 100 * boots[int(0.975 * n_boot) - 1]],
            "wins": wins, "losses": losses, "p": sign_test(wins, losses)}


def by_task(per_task, arm, n_boot=10000, seed=0):
    """Gain over the agent without checks, resampling whole tasks."""
    diffs = [d[arm] - d["none"] for d in per_task.values()]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"diff": sum(diffs) / len(diffs), "better": sum(d > 0 for d in diffs), "worse": sum(d < 0 for d in diffs),
            "ci": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="results/table4/episodes.jsonl")
    ap.add_argument("--out", default="results/table4/table4.json")
    args = ap.parse_args()

    eps = [json.loads(line) for line in Path(args.episodes).read_text(encoding="utf-8").splitlines()]
    by = defaultdict(dict)                      # (condition, arm) -> {(task, seed): 0/1}
    for e in eps:
        by[(e["condition"], e["arm"])][(e["task"], e["seed"])] = int(e["success"])
        by[("all", e["arm"])][(e["condition"], e["task"], e["seed"])] = int(e["success"])
    conds = [c for c in COND_NAMES if any((c, a) in by for a in ARMS)] + ["all"]

    table = {}
    for c in conds:
        row = {}
        for a in ARMS:
            if (c, a) in by:
                v = by[(c, a)]
                row[a] = {"success": 100 * sum(v.values()) / len(v), "n": len(v)}
        for a in ("vote", "checks", "both"):
            if (c, a) in by and (c, "none") in by:
                row[a]["vs_none"] = paired(by[(c, "none")], by[(c, a)])
        table[c] = row

    # What the checks did, and what they cost.
    acts = {}
    for a in ARMS:
        es = [e for e in eps if e["arm"] == a]
        tot = defaultdict(int)
        for e in es:
            for k, v in e["counts"].items():
                tot[k] += v
        blocked = sum(1 for e in es if (e.get("error") or "").startswith("Blocked"))
        acts[a] = {"episodes": len(es), "mean_steps": sum(e["steps"] for e in es) / max(1, len(es)),
                   "mean_seconds": sum(e["seconds"] for e in es) / max(1, len(es)),
                   "ended_blocked": blocked, **tot}

    # Per task, pooled over conditions and seeds.
    per_task = defaultdict(dict)
    for e in eps:
        per_task[e["task"]].setdefault(e["arm"], []).append(int(e["success"]))
    per_task = {t: {a: 100 * sum(v) / len(v) for a, v in d.items()} for t, d in sorted(per_task.items())}
    gains = {a: by_task(per_task, a) for a in ("vote", "checks", "both") if all({"none", a} <= set(d) for d in per_task.values())}

    Path(args.out).write_text(json.dumps({"table": table, "actions": acts, "per_task": per_task, "gain_over_tasks": gains,
                                          "episodes": len(eps)}, indent=1), encoding="utf-8")

    print(f"Table 4: task success (%), {len(eps)} episodes\n")
    print("| Condition | " + " | ".join(ARM_NAMES[a] for a in ARMS) + " |")
    print("|---|" + "---:|" * len(ARMS))
    for c in conds:
        cells = []
        for a in ARMS:
            r = table[c].get(a)
            if not r:
                cells.append("–")
                continue
            s = f"{r['success']:.1f}"
            if "vs_none" in r:
                d = r["vs_none"]
                s += f" ({d['diff']:+.1f})"
            cells.append(s)
        name = "**All**" if c == "all" else COND_NAMES[c]
        print(f"| {name} | " + " | ".join(cells) + " |")

    print("\nPaired against no checks (wins/losses = pairs only one agent solved):\n")
    print("| Condition | Agent | Diff | 95% CI | Wins/Losses | p (sign test) |")
    print("|---|---|---:|---|---:|---:|")
    for c in conds:
        for a in ("vote", "checks", "both"):
            d = table[c].get(a, {}).get("vs_none")
            if d:
                name = "All" if c == "all" else COND_NAMES[c]
                print(f"| {name} | {ARM_NAMES[a]} | {d['diff']:+.1f} | [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}] "
                      f"| {d['wins']}/{d['losses']} | {d['p']:.3g} |")

    print("\nWhat each agent did (totals over its episodes):\n")
    keys = ["episodes", "mean_steps", "mean_seconds", "repaired", "went_back", "regrounded",
            "revoted", "ended_blocked"]
    print("| Agent | " + " | ".join(keys) + " |")
    print("|---|" + "---:|" * len(keys))
    for a in ARMS:
        r = acts[a]
        print(f"| {ARM_NAMES[a]} | " + " | ".join(
            f"{r.get(k, 0):.1f}" if isinstance(r.get(k, 0), float) else str(r.get(k, 0)) for k in keys) + " |")

    print("\nGain over no checks, 95% interval from resampling whole tasks:\n")
    for a, g in gains.items():
        print(f"- {ARM_NAMES[a]}: {g['diff']:+.1f} [{g['ci'][0]:+.1f}, {g['ci'][1]:+.1f}], "
              f"{g['better']} tasks better, {g['worse']} worse")

    print("\nPer task (all conditions):\n")
    print("| Task | " + " | ".join(ARM_NAMES[a] for a in ARMS) + " |")
    print("|---|" + "---:|" * len(ARMS))
    for t, d in per_task.items():
        print(f"| {t} | " + " | ".join(f"{d.get(a, float('nan')):.0f}" for a in ARMS) + " |")


if __name__ == "__main__":
    main()
