from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal
from pydantic import BaseModel, Field


class KernelConfig(BaseModel):
    """Configuration for individual compute kernels without invasive monkey-patching."""
    fused_rms_norm: bool = True
    fused_rope: bool = True
    fused_swiglu: bool = True
    fused_cross_entropy: bool = True
    flash_attention: bool = True
    torch_compile: bool = False
    compile_mode: Literal["default", "reduce-overhead", "max-autotune"] = "max-autotune"


class LoraConfig(BaseModel):
    """Configuration for Low-Rank Adaptation (LoRA / QLoRA)."""
    enabled: bool = True
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0
    target_modules: list[str] | Literal["all-linear"] = "all-linear"
    quantization: Literal["none", "int4", "fp8"] = "none"


class TrainConfig(BaseModel):
    """Unified trainer configuration with cascading runtime overrides."""
    model_name_or_path: str
    max_seq_len: int = 4096
    batch_size: int = 2
    grad_accum_steps: int = 4
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_steps: int = -1
    num_epochs: float = 1.0
    packing: bool = True
    gradient_checkpointing: bool = True
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"

    kernels: KernelConfig = Field(default_factory=KernelConfig)
    lora: LoraConfig = Field(default_factory=LoraConfig)

    def override(self, **kwargs: Any) -> TrainConfig:
        """
        Update top-level or nested configuration fields in place.

        Example:
            config.override(lr=1e-4, lora__rank=64, kernels__fused_cross_entropy=False)
        """
        data = deepcopy(self.model_dump())

        for key, value in kwargs.items():
            if "__" in key:
                section, subkey = key.split("__", 1)
                if section not in data or not isinstance(data[section], dict):
                    raise ValueError(f"Unknown config section: '{section}'")
                if subkey not in data[section]:
                    raise ValueError(f"Unknown parameter '{subkey}' in section '{section}'")
                data[section][subkey] = value
            else:
                if key not in data:
                    raise ValueError(f"Unknown config parameter: '{key}'")
                data[key] = value

        updated = self.__class__.model_validate(data)
        for field_name in self.__class__.model_fields:
            setattr(self, field_name, getattr(updated, field_name))
        return self


class Preset:
    """Balanced configuration presets for different workloads and hardware constraints."""

    @staticmethod
    def qlora_fast(model: str, max_seq_len: int = 4096) -> TrainConfig:
        return TrainConfig(
            model_name_or_path=model,
            max_seq_len=max_seq_len,
            lr=2e-4,
            packing=True,
            lora=LoraConfig(enabled=True, rank=16, alpha=32, quantization="int4"),
            kernels=KernelConfig(torch_compile=True),
        )

    @staticmethod
    def full_finetune(model: str, max_seq_len: int = 4096) -> TrainConfig:
        return TrainConfig(
            model_name_or_path=model,
            max_seq_len=max_seq_len,
            lr=2e-5,
            packing=True,
            lora=LoraConfig(enabled=False),
            kernels=KernelConfig(torch_compile=True),
        )

    @staticmethod
    def low_vram(model: str, max_seq_len: int = 2048) -> TrainConfig:
        return TrainConfig(
            model_name_or_path=model,
            max_seq_len=max_seq_len,
            batch_size=1,
            grad_accum_steps=8,
            gradient_checkpointing=True,
            lora=LoraConfig(enabled=True, rank=8, alpha=16, quantization="int4"),
            kernels=KernelConfig(fused_cross_entropy=True, torch_compile=False),
        )
