"""Reproducible walk-forward model comparison and portable logistic artifacts."""
import argparse
import hashlib
import json
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from database.research import dump, get_engine, migrate, run, utc_now
from ml.research_data import get_bars
from ml.research_features import FEATURES, FEATURE_VERSION, HORIZONS, build_panel, chronological_blocks, label_panel, walk_forward
from ml.research_metrics import metrics, softmax
from ml.research_model import infer

SEED = 42
CONFIG_VERSION = "training-v2"
REDUCED = np.array([FEATURES.index(key) for key in (
    "return_1", "return_5", "return_20", "volatility_20", "sma_distance", "rsi", "volume_change", "range_position",
)])


def window(frame):
    return {"start": frame.session_date.min().date().isoformat(), "end": frame.session_date.max().date().isoformat(),
            "rows": len(frame), "last_label": frame.target_session.max().date().isoformat()}


def baseline(train, frame, threshold):
    prior = np.bincount(train.label.to_numpy(dtype=int), minlength=3) + 1
    majority = np.tile(prior / prior.sum(), (len(frame), 1))
    change = frame["return_1"].to_numpy()
    labels = np.select([change < -threshold, change > threshold], [0, 2], default=1)
    return {"majority_prior": majority, "momentum": 0.15 + 0.55 * np.eye(3)[labels]}


def fit_models(train, compare_trees):
    X = train[FEATURES].to_numpy()
    y = train.label.to_numpy(dtype=int)
    if len(np.unique(y)) != 3:
        raise ValueError("Every fit period must contain all three outcome classes")
    models = {
        f"logistic_c{c}": make_pipeline(
            StandardScaler(), LogisticRegression(C=c, max_iter=500, random_state=SEED),
        ).fit(X, y)
        for c in (0.05, 0.5, 2.0)
    }
    models["logistic_reduced"] = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.5, max_iter=500, random_state=SEED),
    ).fit(X[:, REDUCED], y)
    if compare_trees in {"all", "forest"}:
        weights = compute_sample_weight("balanced", y)
        models["random_forest"] = RandomForestClassifier(
            n_estimators=100, max_depth=6, min_samples_leaf=15, n_jobs=1, random_state=SEED,
        ).fit(X, y, sample_weight=weights)
    if compare_trees == "all":
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, n_jobs=1, random_state=SEED, tree_method="hist",
        ).fit(X, y, sample_weight=weights)
        models["lightgbm"] = LGBMClassifier(
            n_estimators=100, num_leaves=15, learning_rate=0.05, n_jobs=1, random_state=SEED, verbosity=-1,
        ).fit(X, y, sample_weight=weights)
    return models


def compare(models, train, frame, threshold):
    X = frame[FEATURES].to_numpy()
    results = baseline(train, frame, threshold)
    for name, model in models.items():
        # LightGBM attaches its own column names even when fitted on NumPy.
        values = pd.DataFrame(X, columns=model.feature_name_) if name == "lightgbm" else X
        if name == "logistic_reduced":
            values = X[:, REDUCED]
        probabilities = np.asarray(model.predict_proba(values), dtype=float)
        results[name] = probabilities / probabilities.sum(axis=1, keepdims=True)
    if "lightgbm" in models:
        results["legacy_weight_ensemble"] = 0.55 * results["xgboost"] + 0.45 * results["lightgbm"]
    return results


def calibrate(model, calibration_features, labels):
    logits = model.decision_function(calibration_features)
    y = labels.to_numpy(dtype=int)

    def score(log_temperature):
        return log_loss(y, softmax(logits / np.exp(log_temperature)), labels=[0, 1, 2])

    result = minimize_scalar(score, method="bounded", bounds=(-1.6, 1.6))
    return float(np.exp(result.x)) if result.success and score(result.x) < score(0.0) else 1.0


def train_horizon(panels, horizon, threshold, compare_trees):
    frame = pd.concat([label_panel(panel, horizon, threshold) for panel in panels], ignore_index=True)
    frame = frame.dropna(subset=FEATURES + ["label"]).sort_values(["session_date", "instrument_id"])
    if frame.session_date.nunique() < 350:
        raise ValueError("Training requires at least 350 distinct labeled feature sessions")
    train, calibration, test = chronological_blocks(frame)
    fold_results = []
    for fit, validation in walk_forward(train):
        models = fit_models(fit, compare_trees)
        p = compare(models, fit, validation, threshold)
        fold_results.append({
            "train": window(fit), "validation": window(validation),
            "scores": {name: metrics(validation.label, probs) for name, probs in p.items()},
        })
    mean_loss = {
        name: float(np.mean([fold["scores"][name]["log_loss"] for fold in fold_results]))
        for name in fold_results[0]["scores"]
    }
    selection = min((name for name in mean_loss if name.startswith("logistic_")), key=mean_loss.get)
    models = fit_models(train, compare_trees)
    model = models[selection]
    scaler, estimator = model.steps[0][1], model.steps[1][1]
    indices = REDUCED if selection == "logistic_reduced" else np.arange(len(FEATURES))
    temperature = calibrate(model, calibration[FEATURES].to_numpy()[:, indices], calibration.label)
    x = train[FEATURES].to_numpy()
    coefficients = np.zeros((3, len(FEATURES)))
    coefficients[:, indices] = estimator.coef_
    mean, scale = np.zeros(len(FEATURES)), np.ones(len(FEATURES))
    mean[indices], scale[indices] = scaler.mean_, scaler.scale_
    reference = {
        key: np.unique(np.quantile(x[:, index], [0.2, 0.4, 0.6, 0.8])).tolist()
        for index, key in enumerate(FEATURES)
    }
    artifact = {
        "feature_version": FEATURE_VERSION, "features": FEATURES, "horizon": horizon, "threshold": threshold,
        "mean": mean.tolist(), "scale": scale.tolist(), "coef": coefficients.tolist(),
        "intercept": estimator.intercept_.tolist(), "temperature": temperature,
        "importance": dict(zip(FEATURES, np.abs(coefficients).mean(axis=0).tolist())),
        "reference_edges": reference,
        "reference_counts": {key: np.bincount(np.searchsorted(reference[key], x[:, i], side="right"),
                             minlength=len(reference[key]) + 1).tolist() for i, key in enumerate(FEATURES)},
    }
    cal_probs, _ = infer(artifact, calibration[FEATURES])
    cal_score = metrics(calibration.label, cal_probs)
    cal_baselines = {name: metrics(calibration.label, probs)
                     for name, probs in baseline(train, calibration, threshold).items()}
    # Eligibility is decided entirely before scoring the holdout.
    eligible = (len(calibration) >= 100 and cal_score["log_loss"] <= cal_baselines["majority_prior"]["log_loss"]
                and cal_score["macro_f1"] >= cal_baselines["majority_prior"]["macro_f1"])
    heldout, _ = infer(artifact, test[FEATURES])
    test = test.assign(down=heldout[:, 0], neutral=heldout[:, 1], up=heldout[:, 2])
    comparisons = compare(models, train, test, threshold)
    artifact["reference_predictions"] = cal_probs.mean(axis=0).tolist()
    artifact["train_end"] = window(train)["end"]
    artifact["calibration_label_end"] = window(calibration)["last_label"]
    reliability_periods = {
        "train": window(train), "calibration": window(calibration), "test": window(test),
    }
    per_instrument = {
        name: metrics(group.label, group[["down", "neutral", "up"]])
        for name, group in test.groupby("instrument_id")
    }
    per_quarter = {
        str(name): metrics(group.label, group[["down", "neutral", "up"]])
        for name, group in test.groupby(test.session_date.dt.to_period("Q"))
    }
    cutoff = float(train.volatility_20.median())
    per_regime = {
        name: metrics(group.label, group[["down", "neutral", "up"]])
        for name, group in test.groupby(np.where(test.volatility_20 > cutoff, "higher_volatility", "lower_volatility"))
    }
    report = {
        "periods": reliability_periods, "walk_forward": fold_results, "walk_forward_mean_log_loss": mean_loss,
        "selected_portable_model": selection, "promotion_eligible": bool(eligible), "threshold": threshold,
        "calibration": cal_score, "calibration_baselines": cal_baselines, "temperature": temperature,
        "test": metrics(test.label, heldout), "test_comparison": {
            name: metrics(test.label, probs) for name, probs in comparisons.items()
        }, "by_instrument": per_instrument, "by_quarter": per_quarter, "by_regime": per_regime,
        "volatility_regime_cutoff": cutoff,
    }
    return artifact, report, test


def train(engine, instrument_ids, *, compare_trees="none", thresholds=None):
    thresholds = thresholds or HORIZONS
    if set(thresholds) != set(HORIZONS) or any(not np.isfinite(value) or not 0 < value < 1 for value in thresholds.values()):
        raise ValueError("Specify one finite threshold between zero and one for each supported horizon")
    panels = []
    fingerprint = hashlib.sha256()
    started = utc_now()
    with engine.connect() as conn:
        for name in sorted(set(instrument_ids)):
            bars = get_bars(conn, name)
            if bars.empty:
                raise ValueError(f"No market data for {name}")
            fingerprint.update(name.encode())
            fingerprint.update(bars.drop(columns="acquired_at").to_csv(index=False).encode())
            panels.append(build_panel(name, bars))
    packages = ["pandas", "numpy", "scikit-learn", "scipy", "pandas-market-calendars"]
    if compare_trees == "all":
        packages.extend(["xgboost", "lightgbm"])
    config = {"version": CONFIG_VERSION, "seed": SEED, "thresholds": thresholds, "compare_trees": compare_trees,
              "feature_schema": FEATURE_VERSION, "logistic_c": [0.05, 0.5, 2.0],
              "reduced_features": [FEATURES[index] for index in REDUCED], "instruments": sorted(instrument_ids),
              "package_versions": {name: package_version(name) for name in packages}}
    dataset = fingerprint.hexdigest()
    version = hashlib.sha256((dataset + dump(config)).encode()).hexdigest()[:18]
    results = {horizon: train_horizon(panels, horizon, threshold, compare_trees)
               for horizon, threshold in thresholds.items()}
    with engine.begin() as conn:
        run(conn, """INSERT INTO training_runs VALUES (:id, :started, :dataset, :config, :periods)
            ON CONFLICT (id) DO NOTHING""", id=version, started=started, dataset=dataset, config=dump(config),
            periods=dump({h: result[1]["periods"] for h, result in results.items()}))
        for horizon, (artifact, report, _) in results.items():
            model_id = f"{version}-{horizon}d"
            run(conn, """INSERT INTO model_registry VALUES (:id, :training, :horizon, :feature, :created, :artifact, :eligible)
                ON CONFLICT (version) DO NOTHING""", id=model_id, training=version, horizon=horizon,
                feature=FEATURE_VERSION, created=started, artifact=dump(artifact), eligible=report["promotion_eligible"])
            run(conn, """INSERT INTO evaluation_metrics VALUES (:id, 'holdout', :metrics)
                ON CONFLICT (model_version, scope) DO NOTHING""", id=model_id, metrics=dump(report))
    return version, dataset, config, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instrument", action="append")
    parser.add_argument("--compare-trees", nargs="?", const="all", default="none", choices=["none", "forest", "all"])
    parser.add_argument("--thresholds", help="JSON mapping of horizons to return thresholds")
    parser.add_argument("--output", type=Path, default=Path("evaluation/generated"))
    args = parser.parse_args()
    engine = get_engine()
    migrate(engine)
    thresholds = {int(k): v for k, v in json.loads(args.thresholds).items()} if args.thresholds else None
    version, dataset, config, results = train(
        engine, args.instrument or ["DEMO:ATLAS", "DEMO:ORBIT", "DEMO:MARKET"],
        compare_trees=args.compare_trees, thresholds=thresholds,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"training_run": version, "dataset": dataset, "config": config,
              "horizons": {h: result[1] for h, result in results.items()}}
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for horizon, (_, _, test) in results.items():
        test[["instrument_id", "session_date", "target_session", "label", "down", "neutral", "up"]].to_csv(
            args.output / f"holdout-{horizon}d.csv", index=False,
        )
    print(dump({h: {"accuracy": report["test"]["accuracy"], "log_loss": report["test"]["log_loss"],
                    "eligible": report["promotion_eligible"]} for h, (_, report, _) in results.items()}))


if __name__ == "__main__":
    main()
