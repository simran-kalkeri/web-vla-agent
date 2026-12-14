"""
Evaluation Module for VLA Web Agent — Candidate-Based.

Implements all required metrics:
  - Element accuracy (correct element selection by backend_node_id) (C4 FIX)
  - Action accuracy (correct action type)
  - Task success rate (M1 FIX)
  - Mean steps to completion
  - Failure mode breakdown
  - Per-action F1
  - Inference latency measurement
"""
from __future__ import annotations

import dataclasses
import gc
import json
import logging
import math
import os
import time

# Reduce CUDA memory fragmentation (recommended by PyTorch for large models)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class StepResult:
    """Result of a single step evaluation."""
    predicted_action: Dict[str, Any] = field(default_factory=dict)
    ground_truth_action: Dict[str, Any] = field(default_factory=dict)
    action_correct: bool = False
    candidate_correct: bool = False
    value_correct: bool = False
    full_match: bool = False
    latency_ms: float = 0.0
    log_prob: float = 0.0
    parse_success: bool = True
    gt_in_candidates: bool = True


@dataclass
class TaskResult:
    """Result of a full task evaluation."""
    task_id: str = ""
    task: str = ""
    steps: List[StepResult] = field(default_factory=list)
    completed: bool = False
    num_steps: int = 0
    total_latency_ms: float = 0.0
    failure_reason: str = ""


def calibration_metrics(confidences: List[float], correct: List[bool], n_bins: int = 10) -> Dict[str, float]:
    """How well the model's confidence (mean token probability) tracks correctness.

    - ece: expected calibration error over equal-width bins (lower is better)
    - auroc: chance a correct answer gets higher confidence than a wrong one
      (0.5 = confidence is useless, 1.0 = it separates them perfectly)
    - selective_acc@50: accuracy on the 50% of steps the model is most sure of
    """
    n = len(confidences)
    if n == 0:
        return {}
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidences) if (lo < c <= hi) or (b == 0 and c == 0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            conf = sum(confidences[i] for i in idx) / len(idx)
            ece += len(idx) / n * abs(acc - conf)
    out = {"ece": ece, "mean_confidence": sum(confidences) / n}

    pos = [c for c, y in zip(confidences, correct) if y]
    neg = [c for c, y in zip(confidences, correct) if not y]
    if pos and neg:
        wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
        out["auroc"] = wins / (len(pos) * len(neg))

    order = sorted(range(n), key=lambda i: -confidences[i])[: max(1, n // 2)]
    out["selective_acc@50"] = sum(correct[i] for i in order) / len(order)
    return out


class VLAEvaluator:
    """
    Evaluate VLA Web Agent on Mind2Web test sets.

    Computes all required metrics and produces detailed reports.
    Uses candidate-based action format with element identity comparison (C4 FIX).
    """

    def __init__(self, action_types: Optional[List[str]] = None):
        self.action_types = action_types or ["CLICK", "TYPE", "SELECT", "SCROLL"]
        self.results: List[TaskResult] = []
        self.step_results: List[StepResult] = []
        self.task_results: List[bool] = []      # M1: task-level success tracking
        self.api_errors: int = 0                # model calls that failed (not scored)

    def evaluate_step(
        self,
        predicted: Dict[str, Any],
        ground_truth: Dict[str, Any],
        latency_ms: float = 0.0,
        log_prob: float = 0.0,
        candidates: Optional[List[Dict]] = None,
        gt_backend_node_id: int = -1,
    ) -> StepResult:
        """
        Evaluate a single predicted action against ground truth.

        C4 FIX: Compares by element identity (backend_node_id) instead of
        raw candidate index, which changes with every random shuffle.
        """
        pred_action = predicted.get("action", "").upper()
        gt_action = ground_truth.get("action", "").upper()

        action_correct = pred_action == gt_action

        # C4 FIX: Element identity comparison via backend_node_id
        pred_idx = predicted.get("candidate", -1)
        if candidates and gt_backend_node_id >= 0:
            # Resolve predicted candidate's backend_node_id
            pred_node_id = -1
            if isinstance(pred_idx, int) and 0 <= pred_idx < len(candidates):
                pred_node_id = candidates[pred_idx].get("backend_node_id", -1)
            candidate_correct = (pred_node_id == gt_backend_node_id)
        else:
            # Fallback: compare by raw index (legacy behavior)
            gt_candidate = ground_truth.get("candidate", -1)
            candidate_correct = pred_idx == gt_candidate

        pred_value = str(predicted.get("value", "")).strip().lower()
        gt_value = str(ground_truth.get("value", "")).strip().lower()
        value_correct = pred_value == gt_value if gt_value else True

        full_match = action_correct and candidate_correct and value_correct
        if candidates is not None:
            gt_in_candidates = gt_backend_node_id >= 0 and any(
                c.get("backend_node_id", -1) == gt_backend_node_id for c in candidates
            )
        else:
            gt_in_candidates = True

        result = StepResult(
            predicted_action=predicted,
            ground_truth_action=ground_truth,
            action_correct=action_correct,
            candidate_correct=candidate_correct,
            value_correct=value_correct,
            full_match=full_match,
            latency_ms=latency_ms,
            log_prob=log_prob,
            gt_in_candidates=gt_in_candidates,
        )
        self.step_results.append(result)
        return result

    def evaluate_trajectory(
        self,
        steps: List[StepResult],
    ) -> bool:
        """
        M1 FIX: Evaluate task-level success for a trajectory.

        A task is successful only if ALL steps in the trajectory
        have full_match=True.
        """
        task_success = all(r.full_match for r in steps) if steps else False
        self.task_results.append(task_success)
        return task_success

    def evaluate_batch(
        self,
        model,
        samples: list,
        prompt_builder,
        action_decoder,
        max_samples: Optional[int] = None,
        results_path: Optional[str] = None,
        use_screenshot: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate model on a batch of samples.

        If ``results_path`` is given, each finished sample is appended to it
        as one JSON line, and samples already in the file are not re-run, so
        an interrupted run (e.g. an API daily quota) can be resumed. Samples
        where the model call itself failed (``result["error"]``) are not
        scored; they are counted in ``api_errors`` and retried on resume.

        Parameters
        ----------
        model : VLAModel
        samples : list of Mind2WebSample
        prompt_builder : PromptBuilder
        action_decoder : ActionDecoder
        max_samples : int, optional
        """
        eval_samples = samples[:max_samples] if max_samples else samples

        import torch

        done = set()
        if results_path and os.path.exists(results_path):
            with open(results_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    idx = row.pop("index")
                    if idx in done or idx >= len(eval_samples):
                        continue
                    done.add(idx)
                    self.step_results.append(StepResult(**row))
            logger.info(f"Resuming: {len(done)} samples already in {results_path}")

        for i, sample in enumerate(eval_samples):
            if i in done:
                continue
            result = None
            n_before = len(self.step_results)
            try:
                # Build prompt using candidate list
                messages = prompt_builder.build_chat_messages(
                    task=sample.task,
                    candidates=sample.candidates,
                    action_history=sample.action_history,
                    screenshot_placeholder=use_screenshot and sample.screenshot is not None,
                    extra_context=f"Website: {sample.website}" if sample.website else "",
                )

                # Generate (log-probs give the confidence used for calibration)
                start = time.time()
                result = model.generate(
                    messages=messages,
                    image=sample.screenshot if use_screenshot else None,
                    return_log_probs=True,
                )
                latency_ms = (time.time() - start) * 1000

                if result.get("error"):
                    # The model never answered: don't score it as wrong
                    self.api_errors += 1
                    logger.warning(f"Sample {i} skipped, model call failed: {result['error']}")
                    continue

                # Parse prediction
                pred_action = action_decoder.parse(result["text"])
                if pred_action is None:
                    pred_action = {"action": "UNKNOWN"}
                else:
                    pred_action = action_decoder.normalize(pred_action)

                # C4 FIX: Evaluate with element identity comparison
                self.evaluate_step(
                    predicted=pred_action,
                    ground_truth=sample.action,
                    latency_ms=latency_ms,
                    log_prob=result.get("avg_log_prob", 0.0),
                    candidates=sample.candidates,
                    gt_backend_node_id=sample.gt_backend_node_id,
                )

            except Exception as e:
                logger.warning(f"Eval failed for sample {i}: {e}")
                self.step_results.append(StepResult(
                    ground_truth_action=sample.action,
                    parse_success=False,
                ))
            finally:
                del result
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if results_path and len(self.step_results) > n_before:
                row = {"index": i, **dataclasses.asdict(self.step_results[-1])}
                with open(results_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")

            if (i + 1) % 10 == 0:
                mem_mb = torch.cuda.memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0
                logger.info(f"Evaluated {i + 1}/{len(eval_samples)} | GPU mem: {mem_mb:.0f} MB")

        return self.compute_metrics()

    def compute_metrics(self) -> Dict[str, Any]:
        """
        Compute all evaluation metrics.

        Returns dict with:
          - element_accuracy (C4 FIX: renamed from candidate_accuracy)
          - action_accuracy
          - full_match_accuracy
          - task_success_rate (M1 FIX)
          - per_action_f1
          - mean_latency_ms
        """
        if not self.step_results:
            return {}

        total = len(self.step_results)
        valid = [r for r in self.step_results if r.parse_success]

        metrics: Dict[str, Any] = {
            "total_samples": total,
            "valid_samples": len(valid),
            "parse_success_rate": len(valid) / total,
            "api_errors": getattr(self, "api_errors", 0),
        }

        if valid:
            # C4 FIX: renamed to element_accuracy (primary metric name)
            metrics["element_accuracy"] = sum(1 for r in valid if r.candidate_correct) / len(valid)
            metrics["action_accuracy"] = sum(1 for r in valid if r.action_correct) / len(valid)
            metrics["value_accuracy"] = sum(1 for r in valid if r.value_correct) / len(valid)
            metrics["full_match_accuracy"] = sum(1 for r in valid if r.full_match) / len(valid)

            latencies = [r.latency_ms for r in valid if r.latency_ms > 0]
            if latencies:
                metrics["mean_latency_ms"] = sum(latencies) / len(latencies)
                metrics["p95_latency_ms"] = sorted(latencies)[int(len(latencies) * 0.95)]

            log_probs = [r.log_prob for r in valid if r.log_prob != 0]
            if log_probs:
                metrics["mean_log_prob"] = sum(log_probs) / len(log_probs)

            # Candidate recall: is the right element in the list at all?
            # (An upper bound on element accuracy.)
            metrics["candidate_recall"] = sum(1 for r in valid if r.gt_in_candidates) / len(valid)
            metrics["calibration"] = calibration_metrics(
                [math.exp(r.log_prob) for r in valid], [r.full_match for r in valid]
            )

        # M1 FIX: Task-level success rate
        if self.task_results:
            metrics["task_success_rate"] = sum(1 for t in self.task_results if t) / len(self.task_results)
            metrics["total_tasks"] = len(self.task_results)

        # Per-action metrics
        metrics["per_action"] = self._per_action_metrics(valid)

        # Failure breakdown
        metrics["failure_breakdown"] = self._failure_breakdown(valid)

        return metrics

    def _per_action_metrics(self, results: List[StepResult]) -> Dict[str, Dict[str, float]]:
        """Compute per-action-type precision, recall, and F1."""
        per_action: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

        for r in results:
            gt_action = r.ground_truth_action.get("action", "").upper()
            pred_action = r.predicted_action.get("action", "").upper()

            if pred_action == gt_action:
                per_action[gt_action]["tp"] += 1
            else:
                per_action[gt_action]["fn"] += 1
                per_action[pred_action]["fp"] += 1

        metrics = {}
        for action_type in self.action_types + ["UNKNOWN", "STOP"]:
            counts = per_action.get(action_type, {"tp": 0, "fp": 0, "fn": 0})
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            if tp + fp + fn > 0:
                metrics[action_type] = {
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "support": tp + fn,
                }

        return metrics

    def _failure_breakdown(self, results: List[StepResult]) -> Dict[str, int]:
        """Breakdown of failure types."""
        failures = defaultdict(int)
        for r in results:
            if r.full_match:
                continue
            if not r.action_correct:
                failures["wrong_action_type"] += 1
            elif not r.candidate_correct:
                failures["wrong_candidate"] += 1
            elif not r.value_correct:
                failures["wrong_value"] += 1
        failures["total_failures"] = sum(failures.values())
        return dict(failures)

    def reset(self):
        """Reset all stored results."""
        self.results.clear()
        self.step_results.clear()
        self.task_results.clear()

    def print_report(self, metrics: Dict[str, Any]) -> None:
        """Print a human-readable evaluation report."""
        print("\n" + "=" * 60)
        print("  VLA Web Agent — Evaluation Report")
        print("=" * 60)

        print(f"\n  Total samples:      {metrics.get('total_samples', 0)}")
        if metrics.get("api_errors"):
            print(f"  Skipped (API error): {metrics['api_errors']}")
        print(f"  Parse success rate: {metrics.get('parse_success_rate', 0):.1%}")
        print(f"\n  Element accuracy:   {metrics.get('element_accuracy', 0):.1%}")
        print(f"  Action accuracy:    {metrics.get('action_accuracy', 0):.1%}")
        print(f"  Value accuracy:     {metrics.get('value_accuracy', 0):.1%}")
        print(f"  Full match:         {metrics.get('full_match_accuracy', 0):.1%}")

        # M1: Task success rate
        if "task_success_rate" in metrics:
            print(f"\n  Task success rate:  {metrics['task_success_rate']:.1%} ({metrics.get('total_tasks', 0)} tasks)")

        if "mean_latency_ms" in metrics:
            print(f"\n  Mean latency:       {metrics['mean_latency_ms']:.0f}ms")
            print(f"  P95 latency:        {metrics.get('p95_latency_ms', 0):.0f}ms")

        if "per_action" in metrics:
            print("\n  Per-Action F1:")
            for action, m in metrics["per_action"].items():
                print(f"    {action:10s}  P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  N={m['support']}")

        if "failure_breakdown" in metrics:
            print("\n  Failure Breakdown:")
            for ftype, count in metrics["failure_breakdown"].items():
                print(f"    {ftype:25s}: {count}")

        print("\n" + "=" * 60)


def main():
    """Main evaluation entry point."""
    import argparse
    import os

    parser = argparse.ArgumentParser(description="VLA Web Agent Evaluation")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--split", type=str, default="test_task")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--backend", type=str, default="local", choices=["local", "groq"],
                        help="local = Qwen-VL from model.name (+ LoRA checkpoint); groq = Groq cloud API")
    parser.add_argument("--groq-model", type=str, default=None,
                        help="Override the Groq model id from the config")
    parser.add_argument("--streaming", action="store_true",
                        help="Stream the split instead of downloading all of it "
                             "(use with --max-samples)")
    parser.add_argument("--output", type=str, default="evaluation_results.json")
    parser.add_argument("--no-screenshot", action="store_true",
                        help="Ablation: give the model only the task and candidate list")
    parser.add_argument("--shuffle-seed", type=int, default=None,
                        help="Take a seeded random subset of the split instead of its "
                             "first --max-samples rows (which come from only a few tasks)")
    parser.add_argument("--resume", type=str, default=None, metavar="JSONL",
                        help="Per-sample results file: finished samples are appended "
                             "to it and skipped when the command is run again")
    parser.add_argument("--insecure-ssl", action="store_true",
                        help="Skip HTTPS certificate checks (only for networks that "
                             "intercept TLS; also VLA_INSECURE_SSL=1)")
    args = parser.parse_args()

    from utils.net import disable_ssl_verification, insecure_ssl_requested
    if insecure_ssl_requested(args.insecure_ssl):
        disable_ssl_verification()

    from utils.config import load_config
    from utils.logging import get_logger
    from models.prompt_builder import PromptBuilder
    from models.action_decoder import ActionDecoder
    from data.mind2web_loader import Mind2WebLoader

    config = load_config(args.config)
    log = get_logger("vla.eval")

    # Candidate lists are shuffled while loading: fix the seed so every run
    # (and every resumed run) sees the same candidates in the same order.
    import random
    import numpy as np
    random.seed(config.training.seed)
    np.random.seed(config.training.seed)

    # Load model
    if args.backend == "groq":
        from models.groq_model import GroqModel
        model = GroqModel(config=config)
        if args.groq_model:
            model.model_name = args.groq_model
        model.load()
        if args.checkpoint:
            log.warning("--checkpoint is ignored with --backend groq")
    else:
        from models.vla_model import VLAModel
        model = VLAModel(config=config, device=args.device)
        model.load()
        if args.checkpoint:
            model.load_lora(args.checkpoint)

    # Load test data. Scroll augmentation is a training-time trick; it must
    # stay off here so the test set only contains real Mind2Web actions.
    loader = Mind2WebLoader(
        dataset_name=config.data.dataset_name,
        max_dom_nodes=config.data.max_dom_nodes,
        max_neg_candidates=getattr(config.data, "max_neg_candidates", 63),
        scroll_augmentation=False,
    )
    test_samples = loader.build_training_examples(
        split=args.split,
        max_samples=args.max_samples,
        include_screenshot=not args.no_screenshot,
        streaming=args.streaming,
        shuffle_seed=args.shuffle_seed,
    )
    log.info(f"Loaded {len(test_samples)} test samples from {args.split}")

    # Evaluate
    evaluator = VLAEvaluator()
    prompt_builder = PromptBuilder()
    decoder = ActionDecoder()

    metrics = evaluator.evaluate_batch(
        model=model,
        samples=test_samples,
        prompt_builder=prompt_builder,
        action_decoder=decoder,
        max_samples=args.max_samples,
        results_path=args.resume,
        use_screenshot=not args.no_screenshot,
    )

    evaluator.print_report(metrics)

    # Save results
    metrics["run"] = {
        "backend": args.backend,
        "model": getattr(model, "model_name", config.model.name),
        "checkpoint": args.checkpoint,
        "split": args.split,
        "screenshot": not args.no_screenshot,
        "shuffle_seed": args.shuffle_seed,
        "max_samples": args.max_samples,
        "num_samples": len(test_samples),
    }
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
