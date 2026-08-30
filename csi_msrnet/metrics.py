from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def classification_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": 100.0 * accuracy_score(y_true, y_pred),
        "macro_precision": 100.0 * precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": 100.0 * recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": 100.0 * f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def normalized_confusion(y_true, y_pred, labels=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    denom = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, denom, out=np.zeros_like(cm), where=denom != 0)
