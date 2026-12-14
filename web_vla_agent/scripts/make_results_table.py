"""
Build Table 1 (Markdown) from the evaluation JSON files in results/table1/.

Mind2Web convention: steps whose correct element is missing from the
dataset's candidates count as failures. The evaluator skips those steps,
so accuracies here are rescaled from the evaluated steps to all sampled
steps (``--sampled``, 500 per split by default).

    python scripts/make_results_table.py [--dir results/table1] [--sampled 500]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SPLITS = [("test_task", "Cross-Task"), ("test_website", "Cross-Website"),
          ("test_domain", "Cross-Domain")]
SETTINGS = [("zeroshot", "img", "Zero-shot", "yes"), ("zeroshot", "noimg", "Zero-shot", "no"),
            ("finetuned", "img", "Fine-tuned", "yes"), ("finetuned", "noimg", "Fine-tuned", "no")]


def pct(x):
    return f"{100 * x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1] / "results" / "table1"))
    ap.add_argument("--sampled", type=int, default=500)
    args = ap.parse_args()
    d = Path(args.dir)

    def load(tag, split, mode):
        return json.loads((d / f"{tag}_{split}_{mode}.json").read_text())

    print("| Model | Screenshot | Split | Element acc. | Action acc. | Step success | Cand. recall |")
    print("|---|---|---|---|---|---|---|")
    for tag, mode, name, img in SETTINGS:
        for split, label in SPLITS:
            m = load(tag, split, mode)
            k = m["total_samples"] / args.sampled
            print(f"| {name} | {img} | {label} | {pct(m['element_accuracy'] * k)} | "
                  f"{pct(m['action_accuracy'] * k)} | {pct(m['full_match_accuracy'] * k)} | {pct(k)} |")

    print()
    print("| Model | Screenshot | Mean confidence | ECE (lower is better) | AUROC | Step success, 50% most confident |")
    print("|---|---|---|---|---|---|")
    for tag, mode, name, img in SETTINGS:
        cal = [load(tag, s, mode)["calibration"] for s, _ in SPLITS]
        avg = lambda key: sum(c[key] for c in cal) / len(cal)
        print(f"| {name} | {img} | {pct(avg('mean_confidence'))} | {avg('ece'):.2f} | "
              f"{avg('auroc'):.2f} | {pct(avg('selective_acc@50'))} |")


if __name__ == "__main__":
    main()
