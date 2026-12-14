"""
Backbone helpers shared by the model wrapper and the trainer.

Kept free of model downloads so they can be unit-tested on CPU:
  - pick_dtype:                bf16 where supported, fp16 on older GPUs (e.g. T4)
  - select_lora_targets:       exact module names for LoRA on Qwen2-VL / Qwen3-VL
  - configure_image_processor: screenshot size limits expressed in vision tokens
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

import torch

_LM_DEFAULT_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)

# Vision-language bridge modules (projects vision features into the LM).
#   Qwen2-VL:  visual.merger.mlp.{0,2}
#   Qwen3-VL:  visual.merger.linear_fc{1,2}, visual.deepstack_merger_list.N.linear_fc{1,2}
_MERGER_PATTERN = re.compile(r"(^|\.)visual\.(merger|deepstack_merger_list\.\d+)(\.|$)")


def pick_dtype(device: str = "cuda", preference: str = "auto") -> torch.dtype:
    """Choose the compute dtype.

    ``preference`` is "auto", "bfloat16", "float16" or "float32". "auto" uses
    bfloat16 on GPUs that support it (Ampere and newer), float16 on older GPUs
    such as Kaggle's T4, and float32 on CPU.
    """
    explicit = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
                "float16": torch.float16, "fp16": torch.float16,
                "float32": torch.float32, "fp32": torch.float32}
    if preference and preference.lower() in explicit:
        return explicit[preference.lower()]
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return torch.float32
    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch has no `including_emulation`
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if native_bf16 else torch.float16


def select_lora_targets(
    modules: Iterable[Tuple[str, bool]],
    lm_targets: Iterable[str] = _LM_DEFAULT_TARGETS,
    include_vision_merger: bool = True,
) -> List[str]:
    """Return the full names of the modules LoRA should wrap.

    Parameters
    ----------
    modules : iterable of (name, is_linear)
        As produced from ``model.named_modules()``; ``is_linear`` marks
        nn.Linear-like leaves (including bitsandbytes Linear4bit).
    lm_targets : leaf names to adapt in the language model.
    include_vision_merger : also adapt the linear layers of the
        vision-language merger(s), so visual grounding is tuned too.

    Vision-encoder blocks are never targeted (they share leaf names such as
    ``linear_fc1`` with the merger in Qwen3-VL, which is why exact names are
    returned instead of leaf names).
    """
    lm_targets = set(lm_targets)
    selected = []
    for name, is_linear in modules:
        if not name or not is_linear:
            continue
        leaf = name.rsplit(".", 1)[-1]
        in_visual = "visual" in name.split(".")
        if not in_visual and leaf in lm_targets:
            selected.append(name)
        elif include_vision_merger and in_visual and _MERGER_PATTERN.search(name):
            selected.append(name)
    return sorted(selected)


def merge_unit(processor) -> int:
    """Pixels per side covered by one LM vision token (patch_size * merge_size).

    28 for Qwen2-VL (14 * 2), 32 for Qwen3-VL (16 * 2).
    """
    ip = getattr(processor, "image_processor", processor)
    patch = int(getattr(ip, "patch_size", 14) or 14)
    merge = int(getattr(ip, "merge_size", 2) or 2)
    return patch * merge


def configure_image_processor(
    processor, min_tokens: int, max_tokens: int,
) -> Optional[Tuple[int, int]]:
    """Bound the screenshot size by its number of LM vision tokens.

    Expressing the budget in tokens (not pixels) keeps the prompt length the
    same when switching between backbones with different patch sizes.
    Returns (min_pixels, max_pixels), or None if there is no image processor.
    """
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return None
    unit = merge_unit(processor)
    min_px, max_px = min_tokens * unit * unit, max_tokens * unit * unit
    # Newer transformers read `size`; older Qwen2-VL processors read the attrs.
    if isinstance(getattr(ip, "size", None), dict) or hasattr(ip, "size"):
        ip.size = {"shortest_edge": min_px, "longest_edge": max_px}
    ip.min_pixels = min_px
    ip.max_pixels = max_px
    return min_px, max_px
