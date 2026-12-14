"""
LoRA target selection and backbone helpers (models/backbone.py).

Runs on CPU without downloading a model: module names below mirror
``named_modules()`` of Qwen2-VL-2B and Qwen3-VL-2B in recent transformers.
The real names are also printed by the Kaggle smoke run.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from models.backbone import (
    configure_image_processor,
    merge_unit,
    pick_dtype,
    select_lora_targets,
)

LM = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

_LM_LAYER = [
    ("model.language_model.layers.0", False),
    ("model.language_model.layers.0.self_attn", False),
    ("model.language_model.layers.0.self_attn.q_proj", True),
    ("model.language_model.layers.0.self_attn.k_proj", True),
    ("model.language_model.layers.0.self_attn.v_proj", True),
    ("model.language_model.layers.0.self_attn.o_proj", True),
    ("model.language_model.layers.0.mlp", False),
    ("model.language_model.layers.0.mlp.gate_proj", True),
    ("model.language_model.layers.0.mlp.up_proj", True),
    ("model.language_model.layers.0.mlp.down_proj", True),
    ("lm_head", True),
]

QWEN2VL = [
    ("", False),
    ("model.visual.patch_embed.proj", False),          # Conv3d
    ("model.visual.blocks.0.attn.qkv", True),
    ("model.visual.blocks.0.attn.proj", True),
    ("model.visual.blocks.0.mlp", False),
    ("model.visual.blocks.0.mlp.fc1", True),
    ("model.visual.blocks.0.mlp.fc2", True),
    ("model.visual.merger", False),
    ("model.visual.merger.ln_q", False),
    ("model.visual.merger.mlp", False),                # nn.Sequential container
    ("model.visual.merger.mlp.0", True),
    ("model.visual.merger.mlp.1", False),              # GELU
    ("model.visual.merger.mlp.2", True),
] + _LM_LAYER

QWEN3VL = [
    ("", False),
    ("model.visual.patch_embed.proj", False),
    ("model.visual.blocks.0.attn.qkv", True),
    ("model.visual.blocks.0.attn.proj", True),
    ("model.visual.blocks.0.mlp", False),
    ("model.visual.blocks.0.mlp.linear_fc1", True),    # same leaf name as the merger
    ("model.visual.blocks.0.mlp.linear_fc2", True),
    ("model.visual.merger", False),
    ("model.visual.merger.norm", False),
    ("model.visual.merger.linear_fc1", True),
    ("model.visual.merger.linear_fc2", True),
    ("model.visual.deepstack_merger_list.0.linear_fc1", True),
    ("model.visual.deepstack_merger_list.0.linear_fc2", True),
    ("model.language_model.layers.0.self_attn.q_norm", False),
] + _LM_LAYER


def _lm_names():
    return {n for n, lin in _LM_LAYER if lin and n != "lm_head"}


def test_qwen3vl_targets_lm_and_mergers_only():
    targets = set(select_lora_targets(QWEN3VL, LM))
    mergers = {
        "model.visual.merger.linear_fc1", "model.visual.merger.linear_fc2",
        "model.visual.deepstack_merger_list.0.linear_fc1",
        "model.visual.deepstack_merger_list.0.linear_fc2",
    }
    assert targets == _lm_names() | mergers


def test_qwen3vl_vision_blocks_excluded():
    targets = select_lora_targets(QWEN3VL, LM)
    assert not any(".blocks." in n for n in targets)
    assert "lm_head" not in targets


def test_qwen2vl_targets_include_merger_mlp():
    targets = set(select_lora_targets(QWEN2VL, LM))
    assert targets == _lm_names() | {"model.visual.merger.mlp.0", "model.visual.merger.mlp.2"}


def test_containers_and_non_linear_never_targeted():
    targets = select_lora_targets(QWEN2VL, LM)
    assert "model.visual.merger.mlp" not in targets
    assert "model.visual.merger.mlp.1" not in targets
    assert "model.visual.patch_embed.proj" not in targets


def test_merger_can_be_disabled():
    targets = set(select_lora_targets(QWEN3VL, LM, include_vision_merger=False))
    assert targets == _lm_names()


def test_pick_dtype():
    assert pick_dtype("cpu") == torch.float32
    assert pick_dtype("cuda", "float16") == torch.float16
    assert pick_dtype("cpu", "bf16") == torch.bfloat16


def _processor(patch):
    ip = SimpleNamespace(patch_size=patch, merge_size=2, size={}, min_pixels=0, max_pixels=0)
    return SimpleNamespace(image_processor=ip)


def test_image_budget_is_in_tokens_per_backbone():
    q2, q3 = _processor(14), _processor(16)
    assert merge_unit(q2) == 28 and merge_unit(q3) == 32
    assert configure_image_processor(q2, 56, 256) == (56 * 28 * 28, 256 * 28 * 28)
    assert configure_image_processor(q3, 56, 256) == (56 * 32 * 32, 256 * 32 * 32)
    assert q3.image_processor.size == {"shortest_edge": 57344, "longest_edge": 262144}
    assert q3.image_processor.max_pixels == 262144
