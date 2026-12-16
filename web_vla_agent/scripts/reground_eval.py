"""
Table 3 data: self-correcting grounding, measured offline on Mind2Web.

For every step the fine-tuned model is asked several times and every answer
is saved, so the table script can compare re-grounding strategies on exactly
the same steps without re-running the model:

  pass 0     the normal Table 1 prompt (candidates in the loader's order)
  pass 1..P  the same prompt with the candidate list in P other orders
  shortlist  if the passes picked more than one element, one more prompt
             that offers only those elements

Ground truth is only used for scoring, never to decide what to ask.
Runs resume from the .jsonl, like evaluation/evaluate.py.

    python scripts/reground_eval.py --split test_task --checkpoint ckpt/stage1_epoch2 \
        --max-samples 500 --shuffle-seed 42 --out results/table3/test_task.jsonl
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def permuted(candidates, rng):
    cands = [dict(c) for c in candidates]
    rng.shuffle(cands)
    for i, c in enumerate(cands):
        c["candidate_index"] = i
    return cands


def ask(model, prompt_builder, decoder, sample, candidates, use_screenshot):
    """One model call. Returns the chosen element (by identity) and the answer's confidence."""
    messages = prompt_builder.build_chat_messages(
        task=sample.task,
        candidates=candidates,
        action_history=sample.action_history,
        screenshot_placeholder=use_screenshot and sample.screenshot is not None,
        extra_context=f"Website: {sample.website}" if sample.website else "",
    )
    t0 = time.time()
    out = model.generate(messages=messages, image=sample.screenshot if use_screenshot else None,
                         return_log_probs=True)
    latency_ms = (time.time() - t0) * 1000
    if out.get("error"):
        raise RuntimeError(out["error"])
    pred = decoder.parse(out["text"])
    pred = decoder.normalize(pred) if pred else {"action": "UNKNOWN"}
    idx = pred.get("candidate", -1)
    node = candidates[idx].get("backend_node_id", -1) if isinstance(idx, int) and 0 <= idx < len(candidates) else -1
    return {
        "node": node,
        "action": str(pred.get("action", "")).upper(),
        "value": str(pred.get("value", "")).strip(),
        "conf": math.exp(out.get("avg_log_prob", -50.0)),
        "n_candidates": len(candidates),
        "latency_ms": round(latency_ms, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_task")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--max-samples", type=int, default=500)
    ap.add_argument("--shuffle-seed", type=int, default=42)
    ap.add_argument("--perms", type=int, default=4, help="extra passes with re-ordered candidates")
    ap.add_argument("--no-screenshot", action="store_true")
    ap.add_argument("--streaming", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True, help="per-step .jsonl (resumable)")
    args = ap.parse_args()

    import numpy as np
    import torch
    from utils.config import load_config
    from utils.logging import get_logger
    from models.prompt_builder import PromptBuilder
    from models.action_decoder import ActionDecoder
    from models.vla_model import VLAModel
    from data.mind2web_loader import Mind2WebLoader

    config = load_config(args.config)
    log = get_logger("vla.reground")
    # Same seeding as evaluation/evaluate.py, so pass 0 sees Table 1's candidate order
    random.seed(config.training.seed)
    np.random.seed(config.training.seed)

    model = VLAModel(config=config, device=args.device)
    model.load()
    model.load_lora(args.checkpoint)

    loader = Mind2WebLoader(
        dataset_name=config.data.dataset_name,
        max_dom_nodes=config.data.max_dom_nodes,
        max_neg_candidates=getattr(config.data, "max_neg_candidates", 63),
        scroll_augmentation=False,
    )
    samples = loader.build_training_examples(
        split=args.split, max_samples=args.max_samples,
        include_screenshot=not args.no_screenshot,
        streaming=args.streaming, shuffle_seed=args.shuffle_seed,
    )
    log.info(f"Loaded {len(samples)} steps from {args.split} ({args.max_samples} sampled)")

    done = set()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        with open(out_path, encoding="utf-8") as fh:
            done = {json.loads(line)["index"] for line in fh if line.strip()}
        log.info(f"Resuming: {len(done)} steps already in {out_path}")

    pb, dec = PromptBuilder(), ActionDecoder()
    use_img = not args.no_screenshot
    for i, s in enumerate(samples):
        if i in done:
            continue
        try:
            passes = []
            for p in range(args.perms + 1):
                torch.manual_seed(1000 * i + p)
                cands = s.candidates if p == 0 else permuted(s.candidates, random.Random(f"{i}-{p}"))
                passes.append(ask(model, pb, dec, s, cands, use_img))
            picked = []
            for a in passes:
                if a["node"] >= 0 and a["node"] not in picked:
                    picked.append(a["node"])
            shortlist = None
            if len(picked) >= 2:
                short = [c for c in s.candidates if c.get("backend_node_id", -1) in picked]
                torch.manual_seed(1000 * i + 999)
                shortlist = ask(model, pb, dec, s, permuted(short, random.Random(f"{i}-short")), use_img)
        except Exception as e:  # a failed call is retried on resume, never scored
            log.warning(f"step {i} failed: {e}")
            continue
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        row = {
            "index": i,
            "gt_node": s.gt_backend_node_id,
            "gt_action": str(s.action.get("action", "")).upper(),
            "gt_value": str(s.action.get("value", "")).strip(),
            "passes": passes,
            "shortlist": shortlist,
        }
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if (i + 1) % 10 == 0:
            log.info(f"{args.split}: {i + 1}/{len(samples)} steps")

    meta = {"split": args.split, "checkpoint": args.checkpoint, "sampled": args.max_samples,
            "evaluated": len(samples), "perms": args.perms, "screenshot": use_img,
            "shuffle_seed": args.shuffle_seed, "model": config.model.name}
    with open(out_path.with_suffix(".meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


if __name__ == "__main__":
    main()
