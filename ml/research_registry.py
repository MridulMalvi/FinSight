"""Manual model activation and lightweight, versioned batch inference."""
import argparse
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from database.research import dump, get_engine, run, utc_now
from ml.research_data import get_bars
from ml.research_features import FEATURES, FEATURE_VERSION, build_panel
from ml.research_model import explain, infer
from pipelines.catalog import CATALOG, sessions

log = logging.getLogger(__name__)


def promote(engine, version: str):
    with engine.begin() as conn:
        lock_registry(conn)
        activate(conn, version)


def lock_registry(conn):
    if conn.dialect.name == "postgresql":
        run(conn, "SELECT pg_advisory_xact_lock(61239023)")
    else:
        run(conn, "BEGIN IMMEDIATE")


def activate(conn, version):
    model = run(conn, "SELECT horizon, eligible FROM model_registry WHERE version=:version",
                version=version).mappings().one_or_none()
    if not model or not model["eligible"]:
        raise ValueError("Model is missing or failed the development-set promotion criteria")
    horizon = model["horizon"]
    previous = run(conn, "SELECT version FROM champions WHERE horizon=:h", h=horizon).scalar()
    if previous == version:
        return
    run(conn, """INSERT INTO champions VALUES (:h, :v)
        ON CONFLICT (horizon) DO UPDATE SET version=excluded.version""", h=horizon, v=version)
    run(conn, "INSERT INTO model_promotions VALUES (:id,:h,:v,:previous,:at)",
        id=uuid4().hex, h=horizon, v=version, previous=previous,
        at=datetime.now(timezone.utc).isoformat(timespec="microseconds"))


def rollback(engine, horizon: int):
    with engine.begin() as conn:
        lock_registry(conn)
        previous = run(conn, """SELECT previous_version FROM model_promotions WHERE horizon=:horizon
            ORDER BY promoted_at DESC, id DESC LIMIT 1""", horizon=horizon).scalar()
        if not previous:
            raise ValueError("No previous champion for this horizon")
        activate(conn, previous)


def predict_instrument(engine, instrument_id: str, *, demo_run=None, now=None):
    moment = now or datetime.now(timezone.utc)
    started = moment.isoformat(timespec="seconds")
    if demo_run and not instrument_id.startswith("DEMO:"):
        raise ValueError("Candidate snapshots require a synthetic instrument")
    missing_rate = None
    try:
        with engine.begin() as conn:
            active = run(conn, "SELECT active FROM instruments WHERE id=:id", id=instrument_id).scalar()
            if not active:
                raise ValueError("Instrument unavailable")
            bars = get_bars(conn, instrument_id)
            if bars.empty:
                return record(conn, instrument_id, started, "skipped", None, 0, "no_market_data")
            panel = build_panel(instrument_id, bars)
            session = bars.session_date.iloc[-1]
            row = panel.loc[session]
            missing_rate = float(row[FEATURES].isna().mean())
            if missing_rate:
                return record(conn, instrument_id, started, "skipped", missing_rate, 0, "feature_window_incomplete")
            next_sessions = sessions(CATALOG[instrument_id],
                                     (row.session_date + timedelta(days=1)).date().isoformat(),
                                     (row.session_date + timedelta(days=65)).date().isoformat())
            if demo_run:
                models = run(conn, """SELECT version,horizon,artifact FROM model_registry WHERE training_run_id=:id
                    ORDER BY horizon""", id=demo_run).mappings().all()
                forecast_at = row.market_close.isoformat(timespec="seconds")
            else:
                if row.market_close > moment or next_sessions.market_open.iloc[0] <= moment:
                    return record(conn, instrument_id, started, "skipped", missing_rate, 0, "outside_forecast_window")
                models = run(conn, """SELECT m.version,m.horizon,m.artifact FROM model_registry m
                    JOIN champions c ON c.version=m.version ORDER BY m.horizon""").mappings().all()
                forecast_at = started
            if not models:
                return record(conn, instrument_id, started, "skipped", missing_rate, 0, "no_active_models")
            values = row[FEATURES].astype(float)
            features = dump(values.to_dict())
            run(conn, """INSERT INTO technical_features VALUES (:id,:session,:version,:at,:features)
                ON CONFLICT (instrument_id,session_date,version) DO UPDATE SET
                available_at=excluded.available_at,feature_values=excluded.feature_values
                WHERE technical_features.available_at < excluded.available_at
                AND technical_features.feature_values <> excluded.feature_values""",
                id=instrument_id, session=session, version=FEATURE_VERSION, at=forecast_at, features=features)
            count = 0
            for model in models:
                artifact = json.loads(model["artifact"])
                if session <= artifact["calibration_label_end"]:
                    continue
                horizon = model["horizon"]
                target = next_sessions.iloc[horizon - 1]
                probabilities, contributions = infer(artifact, values)
                count += run(conn, """INSERT INTO predictions (
                    instrument_id,session_date,model_version,forecast_at,target_session,target_close_at,reference_close,
                    threshold,down,neutral,up,feature_values,contributions) VALUES (
                    :id,:session,:model,:forecast,:target,:target_close,:close,:threshold,:down,:neutral,:up,:features,:contributions)
                    ON CONFLICT (instrument_id,session_date,model_version) DO NOTHING""",
                    id=instrument_id, session=session, model=model["version"], forecast=forecast_at,
                    target=target.name.date().isoformat(), target_close=target.market_close.isoformat(timespec="seconds"),
                    close=float(row["close"]), threshold=artifact["threshold"], down=float(probabilities[0]),
                    neutral=float(probabilities[1]), up=float(probabilities[2]), features=features,
                    contributions=dump(explain(probabilities, contributions))).rowcount
            return record(conn, instrument_id, started, "success", missing_rate, count)
    except Exception as error:
        log.error("inference_failed instrument=%s type=%s", instrument_id, type(error).__name__)
        with engine.begin() as conn:
            return record(conn, instrument_id, started, "failed", missing_rate, 0, type(error).__name__)


def record(conn, instrument, started, status, missing_rate, count, error=None):
    run(conn, "INSERT INTO inference_runs VALUES (:id,:instrument,:start,:end,:status,:missing,:count,:error)",
        id=uuid4().hex, instrument=instrument, start=started, end=utc_now(), status=status,
        missing=missing_rate, count=count, error=error)
    return {"instrument": instrument, "status": status, "written": count, "reason": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    activation = sub.add_parser("promote")
    activation.add_argument("version")
    previous = sub.add_parser("rollback")
    previous.add_argument("horizon", type=int)
    batch = sub.add_parser("predict")
    batch.add_argument("instrument", choices=CATALOG, nargs="+")
    batch.add_argument("--demo-run")
    args = parser.parse_args()
    engine = get_engine()
    if args.command == "promote":
        promote(engine, args.version)
    elif args.command == "rollback":
        rollback(engine, args.horizon)
    else:
        if args.demo_run and os.environ.get("FINSIGHT_MODE", "demo") != "demo":
            parser.error("--demo-run is only available in demo mode")
        results = [predict_instrument(engine, item, demo_run=args.demo_run) for item in args.instrument]
        print(dump(results))
        if any(record["status"] == "failed" for record in results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
