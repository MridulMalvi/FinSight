"""Join forecasts to complete horizons and report observed operational health."""
import argparse
import json
import os

import numpy as np
import pandas as pd

from database.research import dump, get_engine, run, utc_now
from ml.research_features import FEATURES
from ml.research_metrics import metrics
from pipelines.catalog import CATALOG, sessions


def reconcile(engine, as_of=None):
    cutoff = as_of or utc_now()
    inserted = 0
    with engine.begin() as conn:
        ready = run(conn, """SELECT p.* FROM predictions p LEFT JOIN realized_outcomes o
            ON p.instrument_id=o.instrument_id AND p.session_date=o.session_date AND p.model_version=o.model_version
            JOIN market_prices target ON target.instrument_id=p.instrument_id AND target.session_date=p.target_session
            WHERE p.target_close_at <= :as_of AND target.acquired_at <= :as_of AND o.model_version IS NULL
            ORDER BY p.target_close_at LIMIT 500""", as_of=cutoff).mappings().all()
        for item in ready:
            observed = run(conn, """SELECT session_date,close,split FROM market_prices WHERE instrument_id=:id
                AND session_date > :first AND session_date <= :last AND acquired_at <= :as_of ORDER BY session_date""",
                id=item["instrument_id"], first=item["session_date"], last=item["target_session"], as_of=cutoff).all()
            expected = sessions(CATALOG[item["instrument_id"]], item["session_date"], item["target_session"]).index[1:]
            if [bar.session_date for bar in observed] != expected.strftime("%Y-%m-%d").tolist():
                continue
            if any(bar.split not in (None, 0, 1) for bar in observed):
                continue
            change = observed[-1].close / item["reference_close"] - 1
            threshold = item["threshold"]
            label = 0 if change < -threshold else 2 if change > threshold else 1
            inserted += run(conn, """INSERT INTO realized_outcomes VALUES
                (:id,:session,:version,:at,:change,:label)
                ON CONFLICT (instrument_id,session_date,model_version) DO NOTHING""",
                id=item["instrument_id"], session=item["session_date"], version=item["model_version"],
                at=cutoff, change=change, label=label).rowcount
    return inserted


def psi(expected, observed):
    expected = np.asarray(expected, dtype=float)
    observed = np.asarray(observed, dtype=float)
    p = (expected + 0.5) / (expected.sum() + 0.5 * len(expected))
    q = (observed + 0.5) / (observed.sum() + 0.5 * len(observed))
    return float(((q - p) * np.log(q / p)).sum())


def diagnostics(conn, instrument_id):
    active = [dict(row) for row in run(conn, """SELECT c.horizon,c.version,r.created_at,r.feature_version
        FROM champions c JOIN model_registry r ON r.version=c.version ORDER BY c.horizon""").mappings()]
    jobs = [dict(row) for row in run(conn, """SELECT p.id,p.source,p.started_at,p.finished_at,p.status,p.error,q.report
        FROM pipeline_runs p LEFT JOIN data_quality_reports q ON p.id=q.run_id
        WHERE p.instrument_id=:id ORDER BY p.started_at DESC,p.id LIMIT 12""", id=instrument_id).mappings()]
    for job in jobs:
        job["quality"] = json.loads(job.pop("report") or "null")
    inference = [dict(row) for row in run(conn, """SELECT started_at,status,missing_rate,predictions_written,error
        FROM inference_runs WHERE instrument_id=:id ORDER BY started_at DESC,id LIMIT 20""", id=instrument_id).mappings()]
    recent = run(conn, """SELECT p.model_version,p.feature_values,p.down,p.neutral,p.up,o.label,m.artifact
        FROM predictions p JOIN model_registry m ON m.version=p.model_version LEFT JOIN realized_outcomes o
        ON p.instrument_id=o.instrument_id AND p.session_date=o.session_date AND p.model_version=o.model_version
        WHERE p.instrument_id=:id ORDER BY p.forecast_at DESC,p.model_version LIMIT 800""", id=instrument_id).mappings().all()
    by_model = {}
    for item in recent:
        by_model.setdefault(item["model_version"], []).append(item)
    stats = {}
    drift_limit = float(os.environ.get("FINSIGHT_PSI_ALERT", "0.25"))
    for version, items in by_model.items():
        artifact = json.loads(items[0]["artifact"])
        matured = [item for item in items if item["label"] is not None]
        perf = metrics([item["label"] for item in matured], [[item[k] for k in ("down", "neutral", "up")] for item in matured])
        entry = {"recent_forecasts": len(items), "matured": len(matured), "realized": perf,
                 "feature_psi": None, "prediction_psi": None, "retraining_eligible": False}
        reference = run(conn, """SELECT metrics FROM evaluation_metrics
            WHERE model_version=:version AND scope='holdout'""", version=version).scalar()
        holdout = json.loads(reference)["test"] if reference else None
        if len(items) >= 50:
            values = pd.DataFrame([json.loads(item["feature_values"]) for item in items])
            entry["feature_psi"] = {}
            for key in FEATURES:
                edges = artifact["reference_edges"][key]
                observed = np.bincount(np.searchsorted(edges, values[key], side="right"), minlength=len(edges) + 1)
                entry["feature_psi"][key] = psi(artifact["reference_counts"][key], observed)
            mean_p = np.array([[item[k] for k in ("down", "neutral", "up")] for item in items]).mean(axis=0)
            entry["prediction_psi"] = psi(np.array(artifact["reference_predictions"]) * len(items), mean_p * len(items))
            entry["drift_alert"] = max(entry["prediction_psi"], *entry["feature_psi"].values()) >= drift_limit
        if holdout and len(matured) >= 50:
            entry["accuracy_delta"] = perf["accuracy"] - holdout["accuracy"]
            entry["brier_delta"] = perf["multiclass_brier"] - holdout["multiclass_brier"]
            entry["retraining_eligible"] = bool(
                entry.get("drift_alert") or entry["accuracy_delta"] <= -0.10 or entry["brier_delta"] >= 0.08
            )
        stats[version] = entry
    return {"as_of": utc_now(), "champions": active, "pipeline_runs": jobs, "inference_runs": inference,
            "recent_failed_ingestion": sum(item["status"] == "failed" for item in jobs),
            "recent_failed_inference": sum(item["status"] == "failed" for item in inference),
            "drift_threshold": drift_limit, "forecasts_by_model": stats}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(dump({"realized_outcomes_inserted": reconcile(get_engine())}))


if __name__ == "__main__":
    main()
