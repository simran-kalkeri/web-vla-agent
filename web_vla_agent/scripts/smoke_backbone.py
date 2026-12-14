"""
GPU smoke test for the configured backbone (default Qwen3-VL-2B).

Checks, on one or two real Multimodal-Mind2Web samples:
  1. the model + processor load with the chosen dtype (fp16 on T4)
  2. LoRA attaches to the expected modules (names are written out)
  3. generation works and the action decoder can parse the output
  4. the training collator builds labels and one optimizer step runs
     (with fp16 gradient scaling where needed) without NaNs

Run from web_vla_agent/:
    python scripts/smoke_backbone.py --out out/smoke.json [--model Qwen/Qwen2-VL-2B-Instruct]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="Override model.name")
    ap.add_argument("--split", default="test_task")
    ap.add_argument("--out", default="out/smoke.json")
    args = ap.parse_args()

    import random

    import numpy as np
    import torch

    from data.mind2web_loader import Mind2WebLoader
    from models.action_decoder import ActionDecoder
    from models.prompt_builder import PromptBuilder
    from training.train_supervised import VLATrainer, multimodal_collate_fn
    from utils.config import load_config

    report = {"checks": {}, "errors": []}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    def save():
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)

    def check(name, fn):
        t0 = time.time()
        try:
            value = fn()
            report["checks"][name] = {"ok": True, "seconds": round(time.time() - t0, 1), "value": value}
            print(f"[ok]   {name}: {value}", flush=True)
        except Exception as exc:  # keep going so one run reports everything
            report["checks"][name] = {"ok": False, "seconds": round(time.time() - t0, 1),
                                      "error": f"{type(exc).__name__}: {exc}"}
            report["errors"].append(traceback.format_exc())
            print(f"[FAIL] {name}: {exc}", flush=True)
            traceback.print_exc()
        save()

    cfg = load_config(args.config)
    if args.model:
        cfg.model.name = args.model
    random.seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)
    torch.manual_seed(cfg.training.seed)

    report["env"] = {
        "model": cfg.model.name,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    import transformers
    import peft
    report["env"].update(transformers=transformers.__version__, peft=peft.__version__)

    loader = Mind2WebLoader(
        dataset_name=cfg.data.dataset_name,
        max_dom_nodes=cfg.data.max_dom_nodes,
        max_neg_candidates=getattr(cfg.data, "max_neg_candidates", 63),
        scroll_augmentation=False,
    )
    state = {}

    def load_samples():
        state["samples"] = loader.build_training_examples(
            split=args.split, max_samples=4, include_screenshot=True, streaming=True,
        )
        s = state["samples"][0]
        return {"n": len(state["samples"]), "candidates": len(s.candidates),
                "screenshot": getattr(s.screenshot, "size", None)}

    trainer = VLATrainer(config=cfg, device="cuda")

    def setup():
        trainer.setup()
        m = trainer.model
        names = [n for n, mod in m.model.named_modules() if hasattr(mod, "lora_A")]
        report["lora_modules"] = names
        mergers = [n for n in names if ".visual." in f".{n}."]
        mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        return {"dtype": str(m.dtype), "grad_scaling": trainer.scaler.is_enabled(),
                "lora_modules": len(names), "merger_modules": mergers[:8],
                "image_processor": {k: getattr(m.processor.image_processor, k, None)
                                    for k in ("patch_size", "merge_size", "min_pixels", "max_pixels")},
                "gpu_mem_gb": round(mem, 2)}

    def generate():
        m, s = trainer.model, state["samples"][0]
        pb = PromptBuilder()
        msgs = pb.build_chat_messages(task=s.task, candidates=s.candidates,
                                      action_history=s.action_history,
                                      screenshot_placeholder=s.screenshot is not None)
        m.model.eval()
        t0 = time.time()
        out = m.generate(messages=msgs, image=s.screenshot, return_log_probs=True)
        m.model.train()
        parsed = ActionDecoder().parse(out["text"])
        return {"text": out["text"][:200], "parsed": parsed, "target": s.action,
                "avg_log_prob": round(out["avg_log_prob"], 3),
                "latency_s": round(time.time() - t0, 2)}

    def train_step():
        m = trainer.model
        batch = multimodal_collate_fn(state["samples"][:1], m.processor, PromptBuilder(),
                                      max_seq_length=cfg.training.max_seq_length)
        supervised = int((batch["labels"] != -100).sum())
        seq_len = int(batch["input_ids"].shape[-1])
        losses = []
        for _ in range(2):
            loss = m.compute_loss(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                  labels=batch["labels"], pixel_values=batch.get("pixel_values"),
                                  image_grid_thw=batch.get("image_grid_thw"))
            trainer.scaler.scale(loss).backward()
            trainer.scaler.unscale_(trainer.optimizer)
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in m.model.parameters() if p.requires_grad], 1.0)
            trainer.scaler.step(trainer.optimizer)
            trainer.scaler.update()
            trainer.optimizer.zero_grad()
            losses.append(round(float(loss), 4))
        mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        if not all(np.isfinite(losses)):
            raise RuntimeError(f"non-finite loss: {losses}")
        return {"seq_len": seq_len, "supervised_tokens": supervised, "losses": losses,
                "grad_norm": round(float(gn), 3), "peak_gpu_mem_gb": round(mem, 2)}

    check("load_samples", load_samples)
    check("setup_model_and_lora", setup)
    if "samples" in state and report["checks"]["setup_model_and_lora"]["ok"]:
        check("generate", generate)
        check("train_step", train_step)
    report["passed"] = all(c["ok"] for c in report["checks"].values()) and len(report["checks"]) == 4
    save()
    print("PASSED" if report["passed"] else "FAILED", flush=True)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
