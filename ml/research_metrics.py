"""Multiclass discrimination and probability assessment."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, log_loss, roc_auc_score,
)

from ml.research_features import LABELS


def metrics(labels, probabilities) -> dict:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) == 0:
        return {"count": 0}
    actual = np.eye(3)[y]
    predicted = p.argmax(axis=1)
    matrix = confusion_matrix(y, predicted, labels=[0, 1, 2])
    support = matrix.sum(axis=1)
    reliability = {}
    for j, label in enumerate(LABELS):
        bins = np.minimum((p[:, j] * 10).astype(int), 9)
        reliability[label] = [
            {"mean_probability": float(p[bins == k, j].mean()),
             "fraction_positive": float(actual[bins == k, j].mean()),
             "count": int((bins == k).sum())}
            for k in range(10) if (bins == k).any()
        ]
    return {
        "count": len(y), "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(np.mean(matrix.diagonal()[support > 0] / support[support > 0])),
        "macro_f1": float(f1_score(y, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "classes": classification_report(y, predicted, labels=[0, 1, 2], target_names=LABELS,
                                         output_dict=True, zero_division=0),
        "confusion_matrix": matrix.tolist(),
        "roc_auc_ovr": float(roc_auc_score(y, p, multi_class="ovr")) if len(np.unique(y)) == 3 else None,
        "log_loss": float(log_loss(y, p, labels=[0, 1, 2])),
        "multiclass_brier": float(np.square(p - actual).sum(axis=1).mean()),
        "reliability": reliability,
    }


def softmax(logits):
    values = np.asarray(logits, dtype=float)
    exp = np.exp(values - values.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)
