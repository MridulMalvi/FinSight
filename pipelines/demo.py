"""Export and load verified synthetic research records without server-side training."""
import argparse
import json
import os
from pathlib import Path

from database.research import dump, get_engine, migrate, run, utc_now
from ml.research_registry import predict_instrument
from news.research import seed_news
from pipelines.catalog import CATALOG, seed_catalog, sessions
from pipelines.market import DEMO_END, DEMO_START, SyntheticPrices, ingest

DEFAULT = Path(__file__).resolve().parents[1] / "evaluation" / "demo"


def export(engine, directory):
    benchmark = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    version = benchmark["training_run"]
    with engine.connect() as conn:
        models = [dict(row) for row in run(conn, """SELECT version,horizon,feature_version,created_at,artifact,eligible
            FROM model_registry WHERE training_run_id=:id ORDER BY horizon""", id=version).mappings()]
        simulations = [dict(row) for row in run(conn, """SELECT * FROM backtest_runs
            WHERE model_version IN (SELECT version FROM model_registry WHERE training_run_id=:id)
            AND instrument_id LIKE 'DEMO:%' ORDER BY id""", id=version).mappings()]
    if len(models) != 4 or not simulations:
        raise ValueError("Expected four trained horizons and at least one saved synthetic simulation")
    for model in models:
        model["artifact"] = json.loads(model["artifact"])
        model["eligible"] = bool(model["eligible"])
    for simulation in simulations:
        simulation["result"] = json.loads(simulation["result"])
    manifest = {"models": models, "simulations": simulations}
    (directory / "portable.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def seed(engine, directory=DEFAULT):
    if os.environ.get("FINSIGHT_MODE", "demo") != "demo":
        raise ValueError("Seed synthetic fixtures into a demo database only")
    manifest = json.loads((directory / "portable.json").read_text(encoding="utf-8"))
    benchmark = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    version = benchmark["training_run"]
    migrate(engine)
    seed_catalog(engine)
    for instrument in (item for item in CATALOG if item.startswith("DEMO:")):
        expected = len(sessions(CATALOG[instrument], DEMO_START, DEMO_END))
        with engine.connect() as conn:
            count = run(conn, """SELECT COUNT(*) FROM market_prices WHERE instrument_id=:id AND source='synthetic'
                AND session_date BETWEEN :start AND :end""", id=instrument, start=DEMO_START, end=DEMO_END).scalar()
        if count == expected:
            continue
        result = ingest(engine, SyntheticPrices(), CATALOG[instrument], DEMO_START, DEMO_END)
        if result["status"] != "success":
            raise RuntimeError(f"Failed to initialize synthetic market data for {instrument}")
    seed_news(engine)
    with engine.begin() as conn:
        run(conn, """INSERT INTO training_runs VALUES (:id,:started,:dataset,:config,:periods)
            ON CONFLICT (id) DO NOTHING""", id=version, started=manifest["models"][0]["created_at"],
            dataset=benchmark["dataset"], config=dump(benchmark["config"]),
            periods=dump({h: item["periods"] for h, item in benchmark["horizons"].items()}))
        for model in manifest["models"]:
            if not model["version"].startswith(version + "-"):
                raise ValueError("Artifact version does not match the benchmark")
            run(conn, """INSERT INTO model_registry VALUES (:version,:training,:horizon,:feature_version,
                :created_at,:artifact,:eligible) ON CONFLICT (version) DO NOTHING""",
                **{**model, "training": version, "artifact": dump(model["artifact"]), "eligible": bool(model["eligible"])})
            run(conn, """INSERT INTO evaluation_metrics VALUES (:id,'holdout',:metrics)
                ON CONFLICT (model_version,scope) DO NOTHING""",
                id=model["version"], metrics=dump(benchmark["horizons"][str(model["horizon"])]))
        for simulation in manifest["simulations"]:
            run(conn, """INSERT INTO backtest_runs VALUES (:id,:model_version,:instrument_id,:created_at,:result)
                ON CONFLICT (id) DO NOTHING""", **{**simulation, "result": dump(simulation["result"])})
    results = []
    for instrument in (item for item in CATALOG if item.startswith("DEMO:")):
        with engine.connect() as conn:
            stored = run(conn, """SELECT COUNT(*) FROM predictions WHERE instrument_id=:id AND session_date=:session
                AND model_version LIKE :prefix""", id=instrument, session=DEMO_END, prefix=f"{version}-%").scalar()
        if stored != 4:
            result = predict_instrument(engine, instrument, demo_run=version)
            if result["status"] != "success":
                raise RuntimeError(f"Demo forecast seed failed for {instrument}")
            results.append(result)
    return {"training_run": version, "new_forecasts": results, "finished_at": utc_now()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["seed", "export"], default="seed", nargs="?")
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.action == "export":
        export(get_engine(), args.directory)
    else:
        print(dump(seed(get_engine(), args.directory)))


if __name__ == "__main__":
    main()
