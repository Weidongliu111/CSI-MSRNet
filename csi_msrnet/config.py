from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List
import yaml


@dataclass
class AugmentConfig:
    temporal_scale_min: float = 0.85
    temporal_scale_max: float = 1.15
    amplitude_mul_std: float = 0.05
    amplitude_noise_std: float = 0.01
    temporal_mask_min: float = 0.05
    temporal_mask_max: float = 0.15
    subcarrier_dropout_min: float = 0.05
    subcarrier_dropout_max: float = 0.20
    p_temporal_scale: float = 0.50
    p_amplitude: float = 0.50
    p_temporal_mask: float = 0.40
    p_subcarrier_dropout: float = 0.40
    p_antenna_mask: float = 0.20
    transforms_per_view: int = 2


@dataclass
class ExperimentConfig:
    dataset: str = "UT_HAR"
    data_root: str = "./Data"
    num_classes: int = 7
    input_links: int = 1
    hidden_channels: int = 64
    ema_groups: int = 8
    projection_hidden: int = 256
    projection_dim: int = 128
    dropout: float = 0.30
    temporal_kernels: List[int] = field(default_factory=lambda: [3, 5, 7])
    subcarrier_kernels: List[int] = field(default_factory=lambda: [3, 5, 7])

    seeds: List[int] = field(default_factory=lambda: [42, 43, 44, 45, 46])
    label_ratios: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.10, 0.25, 0.50, 1.00])

    pretrain_epochs: int = 200
    finetune_epochs: int = 100
    batch_size: int = 128
    num_workers: int = 4
    pretrain_lr: float = 1e-3
    finetune_lr: float = 3e-4
    weight_decay: float = 1e-5
    temperature: float = 0.20
    consistency_lambda: float = 0.10
    amp: bool = True
    gradient_checkpointing: bool = False

    normalization: str = "train_zscore"
    output_dir: str = "./outputs"
    augment: AugmentConfig = field(default_factory=AugmentConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    aug = AugmentConfig(**raw.pop("augment", {}))
    return ExperimentConfig(**raw, augment=aug)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False, allow_unicode=True)
