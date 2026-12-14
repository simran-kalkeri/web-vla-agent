"""
Run the Table 1 evaluation grid: every test split, with and without the
screenshot, spread over all visible GPUs (Kaggle gives two T4s).

Each run writes <out>/<tag>_<split>_<img|noimg>.json plus a per-sample
.jsonl, so an interrupted suite resumes where it stopped.

    python scripts/run_eval_suite.py --tag zeroshot --max-samples 500 --out out/
    python scripts/run_eval_suite.py --tag finetuned --checkpoint ckpt/stage1_epoch2 --out out/
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from queue import Empty, Queue

SPLITS = ["test_task", "test_website", "test_domain"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--max-samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42, help="subset shuffle seed")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--modes", nargs="+", default=["img", "noimg"], choices=["img", "noimg"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    gpus = list(range(torch.cuda.device_count())) or [None]
    jobs: Queue = Queue()
    for mode in args.modes:
        for split in args.splits:
            jobs.put((split, mode))
    failures = []

    def worker(gpu):
        while True:
            try:
                split, mode = jobs.get_nowait()
            except Empty:
                return
            name = f"{args.tag}_{split}_{mode}"
            cmd = [sys.executable, "-m", "evaluation.evaluate", "--split", split,
                   "--streaming", "--max-samples", str(args.max_samples),
                   "--shuffle-seed", str(args.seed),
                   "--device", "cuda" if gpu is not None else "cpu",
                   "--output", f"{args.out}/{name}.json",
                   "--resume", f"{args.out}/{name}.jsonl"]
            if mode == "noimg":
                cmd.append("--no-screenshot")
            if args.checkpoint:
                cmd += ["--checkpoint", args.checkpoint]
            env = dict(os.environ)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            t0 = time.time()
            print(f"[gpu {gpu}] start {name}", flush=True)
            with open(f"{args.out}/{name}.log", "w") as log:
                code = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(f"[gpu {gpu}] done  {name} exit={code} {time.time() - t0:.0f}s", flush=True)
            if code != 0:
                failures.append(name)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        raise SystemExit(f"failed: {failures}")


if __name__ == "__main__":
    main()
