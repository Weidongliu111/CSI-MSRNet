from __future__ import annotations
from dataclasses import asdict
import random
import torch
import torch.nn.functional as F
from .config import AugmentConfig


def _temporal_scale(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    # x: [A,S,T]. Resample time, then center crop/pad back to T.
    A, S, T = x.shape
    alpha = random.uniform(lo, hi)
    new_t = max(2, int(round(T * alpha)))
    y = F.interpolate(x.reshape(1, A * S, T), size=new_t,
                      mode="linear", align_corners=False).reshape(A, S, new_t)
    if new_t > T:
        start = (new_t - T) // 2
        y = y[..., start:start + T]
    elif new_t < T:
        pad_left = (T - new_t) // 2
        pad_right = T - new_t - pad_left
        y = F.pad(y, (pad_left, pad_right), mode="replicate")
    return y


def _amplitude_perturb(x: torch.Tensor, mul_std: float, noise_std: float) -> torch.Tensor:
    beta = torch.normal(mean=1.0, std=mul_std, size=(1,), device=x.device, dtype=x.dtype)
    noise = torch.randn_like(x) * noise_std
    return x * beta + noise


def _temporal_mask(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    y = x.clone()
    T = y.shape[-1]
    frac = random.uniform(lo, hi)
    width = max(1, int(round(T * frac)))
    start = random.randint(0, max(0, T - width))
    y[..., start:start + width] = 0
    return y


def _subcarrier_dropout(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    y = x.clone()
    S = y.shape[-2]
    frac = random.uniform(lo, hi)
    n = max(1, int(round(S * frac)))
    idx = torch.randperm(S, device=y.device)[:n]
    y[:, idx, :] = 0
    return y


def _antenna_mask(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] <= 1:
        return x
    y = x.clone()
    idx = random.randrange(x.shape[0])
    y[idx] = 0
    return y


class CSIAugmenter:
    """CSI-aware view constructor used by CSI-MSRNet.

    The revised manuscript specifies five operations and two independently
    sampled transforms per view. The values in configs reproduce that protocol.
    """
    def __init__(self, cfg: AugmentConfig):
        self.cfg = cfg
        self.names = [
            "temporal_scale", "amplitude", "temporal_mask",
            "subcarrier_dropout", "antenna_mask"
        ]
        self.probs = [
            cfg.p_temporal_scale, cfg.p_amplitude, cfg.p_temporal_mask,
            cfg.p_subcarrier_dropout, cfg.p_antenna_mask
        ]

    def _apply(self, name: str, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        if name == "temporal_scale":
            return _temporal_scale(x, c.temporal_scale_min, c.temporal_scale_max)
        if name == "amplitude":
            return _amplitude_perturb(x, c.amplitude_mul_std, c.amplitude_noise_std)
        if name == "temporal_mask":
            return _temporal_mask(x, c.temporal_mask_min, c.temporal_mask_max)
        if name == "subcarrier_dropout":
            return _subcarrier_dropout(x, c.subcarrier_dropout_min, c.subcarrier_dropout_max)
        if name == "antenna_mask":
            return _antenna_mask(x)
        raise KeyError(name)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # Bernoulli selection respecting the stated per-operation probabilities;
        # cap at transforms_per_view and fill if too few are selected.
        active = [i for i, p in enumerate(self.probs) if random.random() < p]
        k = min(self.cfg.transforms_per_view, len(self.names))
        if len(active) > k:
            active = random.sample(active, k)
        elif len(active) < k:
            remaining = [i for i in range(len(self.names)) if i not in active]
            weights = torch.tensor([self.probs[i] for i in remaining], dtype=torch.float)
            need = k - len(active)
            if need > 0 and remaining:
                chosen = torch.multinomial(weights, min(need, len(remaining)), replacement=False).tolist()
                active.extend(remaining[j] for j in chosen)
        y = x.clone()
        for idx in active:
            y = self._apply(self.names[idx], y)
        return y

    def describe(self):
        return asdict(self.cfg)
