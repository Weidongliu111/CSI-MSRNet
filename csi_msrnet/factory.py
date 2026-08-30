from __future__ import annotations
from .config import ExperimentConfig
from .model import CSIMSRNet, EncoderConfig
from .baselines import CNN5, SimCLRCSI, DualStreamCSI, ARCStyleCSI


def build_csi_msrnet(cfg: ExperimentConfig, *, use_temporal=True, use_subcarrier=True, use_ema=True):
    enc = EncoderConfig(
        input_links=cfg.input_links,
        hidden_channels=cfg.hidden_channels,
        temporal_kernels=tuple(cfg.temporal_kernels),
        subcarrier_kernels=tuple(cfg.subcarrier_kernels),
        ema_groups=cfg.ema_groups,
        gradient_checkpointing=cfg.gradient_checkpointing,
        use_temporal=use_temporal,
        use_subcarrier=use_subcarrier,
        use_ema=use_ema,
    )
    return CSIMSRNet(enc, cfg.num_classes, cfg.projection_hidden,
                     cfg.projection_dim, cfg.dropout)


def build_model(name: str, cfg: ExperimentConfig):
    key = name.lower()
    if key in {"csi_msrnet","msrnet","proposed"}:
        return build_csi_msrnet(cfg)
    if key == "cnn5":
        return CNN5(cfg.input_links, cfg.num_classes, cfg.dropout)
    if key in {"simclr","simclr_csi"}:
        return SimCLRCSI(cfg.input_links, cfg.num_classes, cfg.hidden_channels,
                         cfg.projection_hidden, cfg.projection_dim, cfg.dropout)
    if key in {"dualstream","dualconfi_ref"}:
        return DualStreamCSI(cfg.input_links, cfg.num_classes, cfg.hidden_channels,
                             cfg.projection_dim, cfg.dropout)
    if key in {"arc","arc_ref"}:
        return ARCStyleCSI(cfg.input_links, cfg.num_classes, cfg.hidden_channels,
                           cfg.projection_hidden, cfg.projection_dim, cfg.dropout)
    raise ValueError(name)
