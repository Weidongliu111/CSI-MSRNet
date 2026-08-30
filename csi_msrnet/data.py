from __future__ import annotations
from pathlib import Path
import glob
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset, Subset
from sklearn.model_selection import train_test_split


def _np_load_any(path):
    with open(path, "rb") as f:
        return np.load(f, allow_pickle=False)


def _find_named(folder: Path, candidates):
    files = {p.stem.lower(): p for p in folder.glob("*") if p.is_file()}
    for c in candidates:
        if c.lower() in files:
            return files[c.lower()]
    for stem, p in files.items():
        for c in candidates:
            if c.lower() in stem:
                return p
    return None


class TensorCSIDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.x = x.float()
        self.y = y.long()
        self.labels = self.y.cpu().numpy()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]


class NTUFiMatDataset(Dataset):
    def __init__(self, root: str | Path, mean: float | None = None, std: float | None = None,
                 modal: str = "CSIamp"):
        self.root = Path(root)
        self.modal = modal
        class_dirs = sorted([p for p in self.root.iterdir() if p.is_dir()])
        self.class_to_idx = {p.name: i for i, p in enumerate(class_dirs)}
        self.items = []
        for d in class_dirs:
            for f in sorted(d.glob("*.mat")):
                self.items.append((f, self.class_to_idx[d.name]))
        if not self.items:
            raise FileNotFoundError(f"No .mat files found under {self.root}/<class>/*.mat")
        self.labels = np.asarray([y for _, y in self.items], dtype=np.int64)
        self.mean = mean
        self.std = std

    def _read(self, p: Path):
        mat = sio.loadmat(p)
        if self.modal not in mat:
            keys = [k for k in mat if not k.startswith("__")]
            raise KeyError(f"{p} does not contain '{self.modal}'. Available: {keys}")
        x = np.asarray(mat[self.modal], dtype=np.float32)
        # SenseFi NTU-Fi amplitude data may be [342,2000] before temporal subsampling.
        if x.ndim == 2 and x.shape[0] == 342:
            if x.shape[1] >= 2000:
                x = x[:, ::4]
            x = x.reshape(3, 114, -1)
        elif x.ndim == 3:
            if x.shape[0] != 3 and x.shape[-1] == 3:
                x = np.moveaxis(x, -1, 0)
            if x.shape[-1] >= 2000:
                x = x[..., ::4]
        else:
            raise ValueError(f"Unsupported NTU-Fi shape {x.shape} in {p}")
        # Standard benchmark representation is [3,114,500].
        if x.shape[1] != 114:
            raise ValueError(f"Expected 114 subcarriers, got {x.shape} in {p}")
        if x.shape[-1] != 500:
            # Preserve shape by interpolation only if source duration differs.
            xt = torch.from_numpy(x).reshape(1, x.shape[0] * x.shape[1], x.shape[-1])
            xt = torch.nn.functional.interpolate(xt, size=500, mode="linear", align_corners=False)
            x = xt.reshape(x.shape[0], x.shape[1], 500).numpy()
        return x

    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        x = self._read(p)
        if self.mean is not None and self.std is not None:
            x = (x - self.mean) / max(self.std, 1e-8)
        return torch.from_numpy(x).float(), torch.tensor(y, dtype=torch.long)


def _compute_ntu_stats(ds: NTUFiMatDataset):
    # Exact global training-set mean/std, one streaming pass over files.
    n = 0
    mean = 0.0
    M2 = 0.0
    for p, _ in ds.items:
        x = ds._read(p).astype(np.float64).ravel()
        count = x.size
        chunk_mean = x.mean()
        chunk_M2 = ((x - chunk_mean) ** 2).sum()
        if n == 0:
            mean, M2, n = chunk_mean, chunk_M2, count
        else:
            delta = chunk_mean - mean
            total = n + count
            mean += delta * count / total
            M2 += chunk_M2 + delta * delta * n * count / total
            n = total
    return float(mean), float(np.sqrt(M2 / max(n - 1, 1)))


def load_ut_har(data_root: str | Path):
    root = Path(data_root) / "UT_HAR"
    data_dir, label_dir = root / "data", root / "label"
    x_train_p = _find_named(data_dir, ["X_train", "x_train"])
    y_train_p = _find_named(label_dir, ["y_train", "Y_train"])
    x_val_p = _find_named(data_dir, ["X_val", "x_val", "X_valid"])
    y_val_p = _find_named(label_dir, ["y_val", "Y_val", "y_valid"])
    x_test_p = _find_named(data_dir, ["X_test", "x_test"])
    y_test_p = _find_named(label_dir, ["y_test", "Y_test"])
    if not x_train_p or not y_train_p or not x_test_p or not y_test_p:
        raise FileNotFoundError(
            "UT-HAR expected SenseFi arrays under Data/UT_HAR/data and label "
            "(e.g., X_train.csv, X_val.csv, X_test.csv and y_*.csv; files are NumPy binaries)."
        )
    Xtr = _np_load_any(x_train_p).reshape(-1, 1, 250, 90).astype(np.float32)
    ytr = _np_load_any(y_train_p).reshape(-1).astype(np.int64)
    Xte = _np_load_any(x_test_p).reshape(-1, 1, 250, 90).astype(np.float32)
    yte = _np_load_any(y_test_p).reshape(-1).astype(np.int64)
    if x_val_p and y_val_p:
        Xv = _np_load_any(x_val_p).reshape(-1, 1, 250, 90).astype(np.float32)
        yv = _np_load_any(y_val_p).reshape(-1).astype(np.int64)
        Xte = np.concatenate([Xv, Xte], axis=0)
        yte = np.concatenate([yv, yte], axis=0)
    mean, std = float(Xtr.mean()), float(Xtr.std(ddof=1))
    Xtr = (Xtr - mean) / max(std, 1e-8)
    Xte = (Xte - mean) / max(std, 1e-8)
    return TensorCSIDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), \
           TensorCSIDataset(torch.from_numpy(Xte), torch.from_numpy(yte)), \
           {"mean": mean, "std": std}


def load_ntu_fi_har(data_root: str | Path):
    root = Path(data_root) / "NTU-Fi_HAR"
    train_root, test_root = root / "train_amp", root / "test_amp"
    raw_train = NTUFiMatDataset(train_root)
    mean, std = _compute_ntu_stats(raw_train)
    train = NTUFiMatDataset(train_root, mean=mean, std=std)
    test = NTUFiMatDataset(test_root, mean=mean, std=std)
    return train, test, {"mean": mean, "std": std, "class_to_idx": train.class_to_idx}


def load_dataset(name: str, data_root: str | Path):
    key = name.upper().replace("-", "_")
    if key in {"UT_HAR", "UT_HAR_DATA"}:
        return load_ut_har(data_root)
    if key in {"NTU_FI_HAR", "NTU_FI_HAR_DATA"}:
        return load_ntu_fi_har(data_root)
    raise ValueError(f"Unsupported dataset: {name}")


def stratified_subset(dataset: Dataset, ratio: float, seed: int):
    if ratio >= 1.0:
        return dataset
    labels = np.asarray(dataset.labels)
    idx = np.arange(len(labels))
    # Ensure at least one sample/class; train_test_split performs stratified selection.
    n_select = max(len(np.unique(labels)), int(round(len(idx) * ratio)))
    n_select = min(n_select, len(idx))
    selected, _ = train_test_split(
        idx, train_size=n_select, stratify=labels, random_state=seed
    )
    return Subset(dataset, selected.tolist())


class PairViewDataset(Dataset):
    def __init__(self, base: Dataset, augmenter):
        self.base, self.augmenter = base, augmenter
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        x, _ = self.base[i]
        return self.augmenter(x), self.augmenter(x)


class SupervisedAugmentedDataset(Dataset):
    def __init__(self, base: Dataset, augmenter):
        self.base, self.augmenter = base, augmenter
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        x, y = self.base[i]
        return self.augmenter(x), y
