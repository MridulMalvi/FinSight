"""Portable logistic inference with class-specific logit contributions."""
import numpy as np

from ml.research_features import FEATURES, FEATURE_VERSION, LABELS
from ml.research_metrics import softmax


def infer(artifact: dict, features) -> tuple[np.ndarray, np.ndarray]:
    if artifact["feature_version"] != FEATURE_VERSION or artifact["features"] != FEATURES:
        raise ValueError("Model feature schema mismatch")
    values = np.asarray(features, dtype=float)
    coefficients = np.asarray(artifact["coef"], dtype=float)
    scale = np.asarray(artifact["scale"], dtype=float)
    temperature = float(artifact["temperature"])
    if coefficients.shape != (3, len(FEATURES)) or scale.shape != (len(FEATURES),):
        raise ValueError("Invalid model dimensions")
    if not np.isfinite(values).all() or not np.isfinite(coefficients).all() or (scale <= 0).any() or temperature <= 0:
        raise ValueError("Invalid model or input features")
    standardized = (values - artifact["mean"]) / scale
    contributions = standardized[..., None, :] * coefficients / temperature
    logits = contributions.sum(axis=-1) + np.asarray(artifact["intercept"]) / temperature
    if not np.isfinite(logits).all():
        raise ValueError("Invalid model logits")
    return softmax(logits), contributions


def explain(probabilities, contributions) -> dict:
    order = np.argsort(-np.abs(contributions), axis=-1)
    return {
        "method": "standardized logistic feature terms in calibrated class logits",
        "predicted_class": LABELS[int(np.argmax(probabilities))],
        "by_class": {
            label: [{"feature": FEATURES[int(j)], "logit_contribution": float(contributions[i, j])}
                    for j in order[i][:8]]
            for i, label in enumerate(LABELS)
        },
    }
