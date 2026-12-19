#!/usr/bin/env python3
"""Table 4: live tasks on the Corner Shop, with and without action checks.

Serves benchmarks/shop/ on a local port and runs every task under every
condition (one failure mode each) with four agents per seed: no checks, the
vote alone, the action checks alone, and both. All four use the same seed. Success is judged from the
shop's own state (cart, coupon, order), checked before every step, so an
episode ends as soon as its goal is reached.

    python scripts/shop_benchmark.py --checkpoint /path/to/ckpt \
        --out results/table4/episodes.jsonl --seeds 0 1

Re-running with the same --out skips episodes already written.
"""

from __future__ import annotations

import argparse
import asyncio
import builtins
import functools
import http.server
import json
import logging
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.shop_tasks import CONDITIONS, STATE_JS, TASKS, start_url  # noqa: E402

SHOP = Path(__file__).resolve().parents[1] / "benchmarks" / "shop"
# arm: (action checks on, vote on)
ARMS = {"none": (False, False), "vote": (False, True), "checks": (True, False), "both": (True, True)}
NOT_FOUND = (b"<!DOCTYPE html><html><head><title>404 Not Found</title></head>"
             b"<body><h1>404 Not Found</h1><p>This page does not exist.</p>"
             b'<p><a href="index.html">Back to the shop</a></p></body></html>')


class ShopHandler(http.server.SimpleHTTPRequestHandler):
    """Static files, and a 404 page titled like a real site's."""

    def send_error(self, code, message=None, explain=None):
        if code != 404:
            return super().send_error(code, message, explain)
        self.send_response(404)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(NOT_FOUND)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(NOT_FOUND)

    def log_message(self, *args):
        pass


def serve():
    handler = functools.partial(ShopHandler, directory=str(SHOP))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def summarize(steps):
    """Counts of what the checks did over an episode."""
    c = {"repaired": 0, "regrounded": 0, "went_back": 0, "escape": 0, "repeat": 0,
         "revoted": 0, "precheck_fail": 0}
    for s in steps:
        c["revoted"] += bool(s.get("revoted"))
        log = s.get("checks") or []
        c["regrounded"] += sum(1 for e in log[1:] if "stop" not in e)
        for e in log:
            if "stop" in e:
                continue
            c["repaired"] += bool(e.get("repair", {}).get("ok"))
            c["went_back"] += (e.get("post") or {}).get("reason") == "error-page"
            c["escape"] += "escape" in e
            c["repeat"] += bool(e.get("repeat"))
            c["precheck_fail"] += not e["pre"]["ok"]
    return c


def compact(steps):
    out = []
    for s in steps:
        a = s.get("executed") or s.get("action") or {}
        out.append({"action": a.get("action"), "candidate": a.get("candidate"),
                    "value": a.get("value"), "conf": round(s.get("confidence", 0.0), 3),
                    "checks": [
                        {k: v for k, v in e.items() if k in ("element", "pre", "post", "repair", "stop", "repeat")}
                        for e in (s.get("checks") or [])]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="results/table4/episodes.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--tasks", nargs="+", default=[t[0] for t in TASKS])
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import numpy as np
    import torch
    from inference.run_agent import VLAAgent
    from utils.config import load_config

    logging.basicConfig(level=logging.ERROR)
    cfg = load_config()
    cfg.environment.headless = True
    agent = VLAAgent(config=cfg, device=args.device)
    agent.load_model(args.checkpoint)
    revote_below = cfg.checks.revote_below

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["condition"], r["task"], r["arm"]))

    tasks = [t for t in TASKS if t[0] in args.tasks]
    server, base = serve()

    async def goal_reached(env, goal):
        try:
            return bool(goal(await env._page.evaluate(STATE_JS)))
        except Exception:
            return False

    quiet, loud = (lambda *a, **k: None), builtins.print
    total = len(args.seeds) * len(args.conditions) * len(tasks) * len(ARMS)
    n = len(done)
    try:
        for seed in args.seeds:
            for cond in args.conditions:
                for task in tasks:
                    for arm, (checks, vote) in ARMS.items():
                        key = (seed, cond, task[0], arm)
                        if key in done:
                            continue
                        agent.config.checks.enabled = checks
                        agent.config.checks.revote_below = revote_below if vote else 0.0
                        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                        t0 = time.time()
                        builtins.print = quiet
                        try:
                            res = asyncio.run(agent.run_task(
                                start_url(base, task, cond), task[1], max_steps=args.max_steps,
                                goal_check=lambda env, g=task[4]: goal_reached(env, g)))
                        finally:
                            builtins.print = loud
                        rec = {"seed": seed, "condition": cond, "task": task[0], "arm": arm,
                               "success": bool(res.get("goal_reached")),
                               "steps": len(res["steps"]), "error": res.get("error"),
                               "final_url": (res.get("final_url") or "").replace(base, ""),
                               "seconds": round(time.time() - t0, 1),
                               "counts": summarize(res["steps"]), "trace": compact(res["steps"])}
                        with out.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                        n += 1
                        print(f"[{n}/{total}] seed {seed} {cond:10s} {task[0]:16s} {arm:6s} "
                              f"{'OK  ' if rec['success'] else 'fail'} steps={rec['steps']:2d} {rec['seconds']:5.1f}s "
                              f"{(rec['error'] or '')[:70]}", flush=True)
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
