from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augment import CSIAugmenter
from .config import ExperimentConfig
from .data import PairViewDataset, SupervisedAugmentedDataset, stratified_subset
from .losses import pretraining_loss, nt_xent_loss
from .metrics import classification_metrics, normalized_confusion
from .utils import ensure_dir, seed_everything


def _loader(ds, cfg: ExperimentConfig, shuffle: bool, drop_last: bool = False):
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=drop_last, persistent_workers=cfg.num_workers > 0)


def pretrain(model, train_ds, cfg: ExperimentConfig, seed: int, device,
             out_path: str | Path, consistency_lambda: float | None = None):
    seed_everything(seed)
    model = model.to(device)
    augmenter = CSIAugmenter(cfg.augment)
    pair_ds = PairViewDataset(train_ds, augmenter)
    loader = _loader(pair_ds, cfg, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.pretrain_lr,
                                  weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")
    lam = cfg.consistency_lambda if consistency_lambda is None else consistency_lambda
    history = []

    model.train()
    for epoch in range(1, cfg.pretrain_epochs + 1):
        losses, cons, ctr = [], [], []
        for x1, x2 in tqdm(loader, desc=f"SSL seed={seed} ep={epoch}", leave=False):
            x1, x2 = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
                h1, z1 = model.forward_ssl(x1)
                h2, z2 = model.forward_ssl(x2)
                loss, parts = pretraining_loss(h1, z1, h2, z2,
                                               temperature=cfg.temperature,
                                               consistency_lambda=lam)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            cons.append(parts["consistency"])
            ctr.append(parts["contrastive"])
        history.append({"epoch": epoch, "loss": np.mean(losses),
                        "contrastive": np.mean(ctr), "consistency": np.mean(cons)})

    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    torch.save({
        "model": model.state_dict(), "seed": seed, "history": history,
        "temperature": cfg.temperature, "consistency_lambda": lam
    }, out_path)
    return history


def load_pretrained(model, ckpt_path: str | Path, strict=False):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=strict)
    return missing, unexpected


def fine_tune(model, train_ds, test_ds, cfg: ExperimentConfig, seed: int, device,
              label_ratio: float = 1.0, ssl_ckpt: str | Path | None = None,
              supervised_augmentation: bool = False,
              out_path: str | Path | None = None):
    seed_everything(seed)
    if ssl_ckpt is not None:
        load_pretrained(model, ssl_ckpt, strict=False)
    model = model.to(device)
    subset = stratified_subset(train_ds, label_ratio, seed)
    if supervised_augmentation:
        subset = SupervisedAugmentedDataset(subset, CSIAugmenter(cfg.augment))
    tr_loader = _loader(subset, cfg, shuffle=True, drop_last=False)
    te_loader = _loader(test_ds, cfg, shuffle=False, drop_last=False)

    # projector is not used during supervised fine tuning
    params = list(model.encoder.parameters()) + list(model.classifier.parameters()) \
        if hasattr(model, "encoder") else list(model.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.finetune_lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")

    for epoch in range(1, cfg.finetune_epochs + 1):
        model.train()
        for x, y in tqdm(tr_loader, desc=f"FT seed={seed} ratio={label_ratio:g} ep={epoch}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    metrics, y_true, y_pred = evaluate(model, te_loader, device)
    metrics["seed"] = seed
    metrics["label_ratio"] = label_ratio
    metrics["n_labeled"] = len(subset)
    if out_path:
        out_path = Path(out_path)
        ensure_dir(out_path.parent)
        torch.save({"model": model.state_dict(), "metrics": metrics,
                    "y_true": y_true, "y_pred": y_pred}, out_path)
    return metrics, y_true, y_pred


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().numpy()
        ys.append(y.numpy())
        ps.append(pred)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    return classification_metrics(y_true, y_pred), y_true, y_pred


@torch.no_grad()
def evaluate_corruption(model, test_ds, cfg, device, noise_std=0.0, subcarrier_drop=0.0):
    class Corrupt(torch.utils.data.Dataset):
        def __init__(self, base): self.base = base
        def __len__(self): return len(self.base)
        def __getitem__(self, i):
            x, y = self.base[i]
            x = x.clone()
            if noise_std > 0:
                x = x + torch.randn_like(x) * noise_std
            if subcarrier_drop > 0:
                n = max(1, int(round(x.shape[-2] * subcarrier_drop)))
                idx = torch.randperm(x.shape[-2])[:n]
                x[:, idx, :] = 0
            return x, y
    loader = _loader(Corrupt(test_ds), cfg, shuffle=False)
    return evaluate(model, loader, device)[0]


def aggregate_confusions(run_predictions, n_classes):
    cms = [normalized_confusion(y, p, labels=np.arange(n_classes)) for y, p in run_predictions]
    return np.mean(cms, axis=0)


def measure_latency(model, sample, device, warmup=20, repeats=100):
    model.eval().to(device)
    x = sample.to(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats): _ = model(x)
        if device.type == "cuda": torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return 1000.0 * dt / repeats / x.shape[0]
