from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import ProjectionHead


class CNN5(nn.Module):
    """Small supervised CSI CNN used as a local baseline."""
    def __init__(self, in_ch, num_classes, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        )
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, num_classes))
    def forward(self, x): return self.fc(self.features(x))


class PlainCSIEncoder(nn.Module):
    """Compact backbone for protocol-matched SimCLR-CSI baseline."""
    def __init__(self, in_ch, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.Conv2d(hidden, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(),
        )
    def forward(self, x): return F.adaptive_avg_pool2d(self.net(x), 1).flatten(1)


class SimCLRCSI(nn.Module):
    def __init__(self, in_ch, num_classes, hidden=64, proj_hidden=256, proj_dim=128, dropout=.3):
        super().__init__()
        self.encoder = PlainCSIEncoder(in_ch, hidden)
        self.projector = ProjectionHead(hidden, proj_hidden, proj_dim)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))
    def encode(self, x): return self.encoder(x)
    def forward_ssl(self, x):
        h = self.encode(x); return h, self.projector(h)
    def forward(self, x): return self.classifier(self.encode(x))


class DualStreamCSI(nn.Module):
    """Protocol-matched dual-stream reference baseline.

    It separates temporal and subcarrier convolutions and concatenates their
    pooled features. This is a clean-room reference baseline inspired by the
    channel/temporal two-stream principle; it is NOT source code from DualConFi.
    """
    def __init__(self, in_ch, num_classes, hidden=64, proj_dim=128, dropout=.3):
        super().__init__()
        h = hidden // 2
        self.temporal = nn.Sequential(
            nn.Conv2d(in_ch, h, (1,7), padding=(0,3), bias=False), nn.BatchNorm2d(h), nn.ReLU(),
            nn.Conv2d(h, h, (1,5), padding=(0,2), groups=h, bias=False), nn.ReLU())
        self.subcarrier = nn.Sequential(
            nn.Conv2d(in_ch, h, (7,1), padding=(3,0), bias=False), nn.BatchNorm2d(h), nn.ReLU(),
            nn.Conv2d(h, h, (5,1), padding=(2,0), groups=h, bias=False), nn.ReLU())
        self.projector = ProjectionHead(hidden, 256, proj_dim)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))
    def encode(self, x):
        a = F.adaptive_avg_pool2d(self.temporal(x),1).flatten(1)
        b = F.adaptive_avg_pool2d(self.subcarrier(x),1).flatten(1)
        return torch.cat([a,b],1)
    def forward_ssl(self,x):
        h=self.encode(x); return h,self.projector(h)
    def forward(self,x): return self.classifier(self.encode(x))


class ARCStyleCSI(SimCLRCSI):
    """Reference antenna-response-consistency baseline.

    The ARC-specific training rule is implemented in engine.arc_consistency_loss.
    This is a protocol-matched clean-room baseline, not the original authors' code.
    """
    pass
