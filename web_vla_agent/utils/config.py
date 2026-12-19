"""
Configuration system for VLA Web Agent (Multimodal Sequential VLM).

Loads defaults from dataclasses, optionally overridden by YAML.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class ModelConfig:
    # Any Qwen-VL loadable with AutoModelForImageTextToText.
    # e.g. "Qwen/Qwen3-VL-4B-Instruct" for a larger model.
    name: str = "Qwen/Qwen3-VL-2B-Instruct"
    dtype: str = "auto"                 # auto = bf16 where supported, fp16 on T4
    attn_implementation: str = "sdpa"
    use_fast_processor: bool = False
    max_new_tokens: int = 256
    temperature: float = 0.1
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    # QLoRA
    use_qlora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"]
    )
    quantization_bits: int = 4
    lora_vision_merger: bool = True     # also adapt the vision-language merger
    action_types: List[str] = field(
        default_factory=lambda: ["CLICK", "TYPE", "SELECT", "SCROLL"]
    )
    # Screenshot size in LM vision tokens (after the 2x2 merge). Pixels are
    # derived per backbone: tokens * (patch * merge)^2, i.e. 28^2 for
    # Qwen2-VL and 32^2 for Qwen3-VL, so prompt length stays the same.
    # Must fit within the 2048 budget alongside 64 candidates (~960 tokens).
    image_min_tokens: int = 56
    image_max_tokens: int = 256


@dataclass
class TrainingConfig:
    stage1_epochs: int = 5
    stage2_epochs: int = 5           # aligned: was 10 in dataclass, 3 in yaml → 5
    stage3_epochs: int = 0
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 42
    save_every_n_epochs: int = 1
    checkpoint_dir: str = "checkpoints"
    logging_steps: int = 10
    max_seq_length: int = 2048


@dataclass
class DataConfig:
    dataset_name: str = "osunlp/Multimodal-Mind2Web"
    max_dom_nodes: int = 500
    max_action_history: int = 10
    max_text_per_node: int = 200
    scroll_augmentation: bool = True
    scroll_aug_ratio: float = 0.05   # aligned with config.yaml (was 0.2)
    max_neg_candidates: int = 63     # 63 neg + 1 pos = 64 total (I3)
    max_candidates: int = 64         # standardized candidate count (I3)


@dataclass
class EnvironmentConfig:
    headless: bool = False
    viewport_width: int = 1280
    viewport_height: int = 720
    timeout_ms: int = 30000
    episode_timeout_s: float = 600.0
    max_steps: int = 30
    max_scroll_attempts: int = 3


@dataclass
class UncertaintyConfig:
    min_log_prob_threshold: float = -2.0
    beam_width: int = 3
    max_regenerations: int = 2


@dataclass
class ChecksConfig:
    """Self-correcting grounding in live runs (inference/action_checks.py)."""
    # Check each action before and after it runs, and recover when it fails.
    enabled: bool = True
    # Re-ask with shuffled candidates when the answer's confidence is below this.
    # 0.95 is the median confidence of the fine-tuned model on Mind2Web (Table 3),
    # so about half the steps get re-asked; 0 turns re-asking off.
    revote_below: float = 0.95
    revote_passes: int = 4
    # Elements to give up on per step before stopping the step.
    max_retries: int = 2
    # Switch to another element only if the model is at least this sure of it;
    # otherwise stop the step and report what blocked it.
    reground_min_conf: float = 0.95
    # Time for the page to react before the after-action check (ms).
    settle_ms: int = 400


@dataclass
class EvaluationConfig:
    splits: List[str] = field(
        default_factory=lambda: ["test_task", "test_website", "test_domain"]
    )


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_dir: str = "logs"
    use_wandb: bool = False
    wandb_project: str = "web-vla-agent"


@dataclass
class GroqConfig:
    """Settings for the Groq cloud inference backend."""
    # Vision-capable model recommended for web agent tasks
    model: str = "qwen/qwen3.8-27b"
    max_new_tokens: int = 256
    temperature: float = 0.2
    top_p: float = 0.9


@dataclass
class VLAConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    checks: ChecksConfig = field(default_factory=ChecksConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    groq: GroqConfig = field(default_factory=GroqConfig)


_CONFIG_TYPES = (
    ModelConfig, TrainingConfig, DataConfig, EnvironmentConfig,
    UncertaintyConfig, ChecksConfig, EvaluationConfig, LoggingConfig, GroqConfig,
)


def _update_dataclass(dc: object, overrides: dict) -> None:
    """Recursively update a dataclass instance from a dict."""
    for key, value in overrides.items():
        if not hasattr(dc, key):
            continue
        current = getattr(dc, key)
        if isinstance(current, _CONFIG_TYPES):
            _update_dataclass(current, value)
        else:
            setattr(dc, key, value)


def load_config(yaml_path: Optional[str] = None) -> VLAConfig:
    """Create VLAConfig with defaults, optionally overlay from YAML."""
    cfg = VLAConfig()

    if yaml_path is None:
        yaml_path = os.environ.get("VLA_CONFIG")
    if yaml_path is None:
        project_root = Path(__file__).resolve().parent.parent
        candidate = project_root / "configs" / "default.yaml"
        if candidate.exists():
            yaml_path = str(candidate)

    if yaml_path and Path(yaml_path).exists():
        with open(yaml_path, "r", encoding="utf-8") as fh:
            overrides = yaml.safe_load(fh) or {}
        _update_dataclass(cfg, overrides)

    return cfg
