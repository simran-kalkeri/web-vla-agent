"""Evaluation: API failures are not scored, and runs can be resumed."""
from __future__ import annotations

import json
from types import SimpleNamespace

from evaluation.evaluate import VLAEvaluator
from models.action_decoder import ActionDecoder
from models.prompt_builder import PromptBuilder


def _samples(n):
    cands = [
        {"candidate_index": 0, "tag": "button", "text": "Search", "backend_node_id": 10},
        {"candidate_index": 1, "tag": "a", "text": "Help", "backend_node_id": 11},
    ]
    return [
        SimpleNamespace(
            task="Search for flights", candidates=cands, action_history=[],
            screenshot=None, website="example.com",
            action={"action": "CLICK", "candidate": 0}, gt_backend_node_id=10,
        )
        for _ in range(n)
    ]


class FakeModel:
    """Answers correctly, except for the calls listed in `fail_on`."""

    def __init__(self, fail_on=()):
        self.calls = 0
        self.fail_on = set(fail_on)

    def generate(self, messages, image=None, return_log_probs=False):
        self.calls += 1
        if self.calls in self.fail_on:
            return {"text": "", "error": "RateLimitError: quota"}
        return {"text": '{"action": "CLICK", "candidate": 0}'}


def _run(model, samples, path):
    ev = VLAEvaluator()
    metrics = ev.evaluate_batch(model, samples, PromptBuilder(), ActionDecoder(),
                                results_path=str(path))
    return ev, metrics


def test_api_errors_are_skipped_not_scored(tmp_path):
    ev, metrics = _run(FakeModel(fail_on={2}), _samples(3), tmp_path / "r.jsonl")
    assert metrics["total_samples"] == 2
    assert metrics["api_errors"] == 1
    assert metrics["element_accuracy"] == 1.0


def test_resume_reruns_only_missing_samples(tmp_path):
    path = tmp_path / "r.jsonl"
    _run(FakeModel(fail_on={2}), _samples(3), path)
    assert [json.loads(l)["index"] for l in path.read_text().splitlines()] == [0, 2]

    model = FakeModel()
    ev, metrics = _run(model, _samples(3), path)
    assert model.calls == 1                      # only sample 1 was re-run
    assert metrics["total_samples"] == 3
    assert metrics["api_errors"] == 0


def test_calibration_metrics():
    from evaluation.evaluate import calibration_metrics

    perfect = calibration_metrics([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert perfect["auroc"] == 1.0
    assert perfect["selective_acc@50"] == 1.0
    useless = calibration_metrics([0.5, 0.5, 0.5, 0.5], [True, False, True, False])
    assert useless["auroc"] == 0.5
    assert abs(useless["ece"]) < 1e-9          # 50% sure, 50% right
    over = calibration_metrics([1.0, 1.0], [False, False])
    assert over["ece"] == 1.0 and "auroc" not in over


def test_candidate_recall_flag():
    from evaluation.evaluate import VLAEvaluator

    ev = VLAEvaluator()
    cands = [{"backend_node_id": 5}, {"backend_node_id": 7}]
    hit = ev.evaluate_step({"action": "CLICK", "candidate": 1}, {"action": "CLICK"},
                           candidates=cands, gt_backend_node_id=7)
    miss = ev.evaluate_step({"action": "CLICK", "candidate": 1}, {"action": "CLICK"},
                            candidates=cands, gt_backend_node_id=9)
    assert hit.gt_in_candidates and hit.candidate_correct
    assert not miss.gt_in_candidates and not miss.candidate_correct
