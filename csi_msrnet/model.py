from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class EncoderConfig:
    input_links: int
    hidden_channels: int = 64
    temporal_kernels: Sequence[int] = (3, 5, 7)
    subcarrier_kernels: Sequence[int] = (3, 5, 7)
    ema_groups: int = 8
    gradient_checkpointing: bool = False
    use_temporal: bool = True
    use_subcarrier: bool = True
    use_ema: bool = True


class DepthwiseSeparable2d(nn.Module):
    def __init__(self, c: int, kernel_size, padding):
        super().__init__()
        self.dw = nn.Conv2d(c, c, kernel_size=kernel_size, padding=padding,
                            groups=c, bias=False)
        self.pw = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class EMA(nn.Module):
    """Independent implementation of Efficient Multi-Scale Attention style refinement.

    Input/output shape: [B,C,H,W]. C must be divisible by groups.
    """
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        if channels % groups != 0:
            raise ValueError("channels must be divisible by groups")
        self.groups = groups
        cg = channels // groups
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.pool_hw = nn.AdaptiveAvgPool2d((1, 1))
        self.conv1 = nn.Conv2d(cg, cg, 1, bias=True)
        self.conv3 = nn.Conv2d(cg, cg, 3, padding=1, bias=True)
        self.gn = nn.GroupNorm(cg, cg)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        b, c, h, w = x.shape
        g = self.groups
        xg = x.reshape(b * g, c // g, h, w)
        xh = self.pool_h(xg)                         # [bg,cg,h,1]
        xw = self.pool_w(xg).transpose(2, 3)        # [bg,cg,w,1]
        hw = self.conv1(torch.cat([xh, xw], dim=2))
        ah, aw = torch.split(hw, [h, w], dim=2)
        gated = xg * ah.sigmoid() * aw.transpose(2, 3).sigmoid()
        x1 = self.gn(gated)
        x2 = self.conv3(xg)

        q1 = self.softmax(self.pool_hw(x1).flatten(2).transpose(1, 2))
        k1 = x2.flatten(2)
        q2 = self.softmax(self.pool_hw(x2).flatten(2).transpose(1, 2))
        k2 = x1.flatten(2)
        weights = torch.bmm(q1, k1) + torch.bmm(q2, k2)  # [bg,1,hw]
        weights = weights.reshape(b * g, 1, h, w).sigmoid()
        return (xg * weights).reshape(b, c, h, w)


class TemporalSubcarrierEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        c = cfg.hidden_channels
        self.cfg = cfg
        self.proj = nn.Sequential(
            nn.Conv2d(cfg.input_links, c, 1, bias=False),
            nn.BatchNorm2d(c), nn.ReLU(inplace=True)
        )
        self.temporal = nn.ModuleList([
            DepthwiseSeparable2d(c, (1, k), (0, k // 2)) for k in cfg.temporal_kernels
        ]) if cfg.use_temporal else nn.ModuleList()
        self.subcarrier = nn.ModuleList([
            DepthwiseSeparable2d(c, (k, 1), (k // 2, 0)) for k in cfg.subcarrier_kernels
        ]) if cfg.use_subcarrier else nn.ModuleList()
        n_branches = len(self.temporal) + len(self.subcarrier)
        if n_branches == 0:
            raise ValueError("At least one temporal or subcarrier branch must be enabled")
        self.fusion = nn.Sequential(
            nn.Conv2d(c * n_branches, c, 1, bias=False),
            nn.BatchNorm2d(c), nn.ReLU(inplace=True)
        )
        self.residual = nn.Sequential(
            nn.Conv2d(cfg.input_links, c, 1, bias=False),
            nn.BatchNorm2d(c)
        )
        self.ema = EMA(c, cfg.ema_groups) if cfg.use_ema else nn.Identity()
        self.out_act = nn.ReLU(inplace=True)

    def _branch(self, m, x):
        if self.cfg.gradient_checkpointing and self.training and x.requires_grad:
            return checkpoint(m, x, use_reentrant=False)
        return m(x)

    def forward_map(self, x):
        z = self.proj(x)
        branches = [self._branch(m, z) for m in self.temporal]
        branches += [self._branch(m, z) for m in self.subcarrier]
        fused = self.fusion(torch.cat(branches, dim=1))
        fused = self.out_act(fused + self.residual(x))
        return self.ema(fused)

    def forward(self, x):
        fmap = self.forward_map(x)
        return F.adaptive_avg_pool2d(fmap, 1).flatten(1)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim=64, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim)
        )
    def forward(self, x): return self.net(x)


class CSIMSRNet(nn.Module):
    def __init__(self, encoder_cfg: EncoderConfig, num_classes: int,
                 projection_hidden: int = 256, projection_dim: int = 128,
                 dropout: float = 0.30):
        super().__init__()
        self.encoder = TemporalSubcarrierEncoder(encoder_cfg)
        c = encoder_cfg.hidden_channels
        self.projector = ProjectionHead(c, projection_hidden, projection_dim)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, num_classes))

    def encode(self, x): return self.encoder(x)
    def project(self, h): return self.projector(h)
    def classify(self, h): return self.classifier(h)
    def forward(self, x): return self.classify(self.encode(x))
    def forward_ssl(self, x):
        h = self.encode(x)
        return h, self.project(h)
