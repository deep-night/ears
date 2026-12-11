"""Configuration dataclasses + YAML loader (no third-party deps beyond pyyaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import yaml


@dataclass
class ModelConfig:
    name_or_path: str = "Qwen/Qwen2.5-7B-Instruct"
    dtype: str = "bf16"
    attn_implementation: Optional[str] = None


@dataclass
class DataConfig:
    num_documents: int = 10
    num_prospective_queries: int = 8


@dataclass
class ConsolidationConfig:
    method: str = "lora"  # "lora" (synaptic) | "structural" (Cortex)
    lora_r: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    ffn_target_modules: List[str] = field(
        default_factory=lambda: ["gate_proj", "up_proj", "down_proj"]
    )
    epochs: int = 3
    lr: float = 2.0e-4
    batch_size: int = 2
    grad_accum: int = 4
    use_mse: bool = False
    mse_weight: float = 0.1
    kl_temperature: float = 2.0
    replay: bool = False
    replay_buffer_size: int = 64


@dataclass
class EvalConfig:
    general_probe: bool = True
    max_new_tokens: int = 64
    do_sample: bool = False


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = 0
    output_dir: str = "outputs"

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            model=ModelConfig(**d.get("model", {})),
            data=DataConfig(**d.get("data", {})),
            consolidation=ConsolidationConfig(**d.get("consolidation", {})),
            eval=EvalConfig(**d.get("eval", {})),
            seed=d.get("seed", 0),
            output_dir=d.get("output_dir", "outputs"),
        )
