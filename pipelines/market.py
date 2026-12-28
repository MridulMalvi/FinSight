"""Bounded, incremental ingestion of completed daily market sessions."""
import argparse
import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np
import pandas as pd

from database.research import dump, get_engine, migrate, prune_operational_records, run, utc_now
from ingestion.csv_provider import CSVMarketDataProvider
from pipelines.catalog import CATALOG, Instrument, seed_catalog, sessions
from pipelines.quality import session_dates, validate_bars

log = logging.getLogger(__name__)
PROCESSING_VERSION = "ohlcv-v1"
DEMO_START = "2021-01-01"
DEMO_END = "2025-12-31"
MAX_DAYS = 3653


class PriceProvider(Protocol):
    source: str

    def fetch(self, instrument: Instrument, start: str, end: str) -> pd.DataFrame: ...


@dataclass
class CSVPrices:
    path: Path
    source: str = "local_csv"

    def fetch(self, instrument: Instrument, start: str, end: str) -> pd.DataFrame:
        if self.path.stat().st_size > 12_000_000:
            raise ValueError("CSV exceeds 12 MB")
        raw = CSVMarketDataProvider().read_raw(str(self.path))
        dates = session_dates(raw["date"], instrument.timezone)
        return raw.loc[dates.between(start, end) | dates.isna()]


class YahooPrices:
    source = "yahoo"

    def fetch(self, instrument: Instrument, start: str, end: str) -> pd.DataFrame:
        if os.environ.get("FINSIGHT_ALLOW_YAHOO") != "true" or not instrument.provider_symbol:
            raise ValueError("Yahoo ingestion is disabled for this instrument")
        import yfinance as yf

        exclusive_end = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
        raw = yf.Ticker(instrument.provider_symbol).history(
            start=start, end=exclusive_end, auto_adjust=False, actions=True, timeout=10, raise_errors=True,
        )
        if raw.empty:
            raise ValueError("No bars were returned")
        raw.index = raw.index.tz_convert(instrument.timezone).tz_localize(None)
        raw.index.name = "date"
        raw = raw.reset_index().rename(columns={
            "Adj Close": "adj_close", "Dividends": "dividend", "Stock Splits": "split",
        })
        raw.columns = raw.columns.str.lower()
        return raw


class SyntheticPrices:
    source = "synthetic"

    def fetch(self, instrument: Instrument, start: str, end: str) -> pd.DataFrame:
        if instrument.exchange != "DEMO":
            raise ValueError("Synthetic data requires a demo instrument")
        index = sessions(instrument, DEMO_START, DEMO_END).index
        seed = {"DEMO:ATLAS": 41, "DEMO:ORBIT": 57, "DEMO:MARKET": 83}[instrument.id]
        rng = np.random.default_rng(seed)
        market = np.random.default_rng(83).normal(0.00025, 0.009, len(index))
        residual = rng.normal(0, 0.013, len(index)) if seed != 83 else np.zeros(len(index))
        lag_market = np.r_[0, market[:-1]]
        close = (60 + seed) * np.exp(np.cumsum(market + residual + 0.12 * lag_market))
        opening = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, len(index)))
        spread = rng.uniform(0.001, 0.018, len(index))
        frame = pd.DataFrame({
            "date": index, "open": opening, "close": close, "high": np.maximum(opening, close) * (1 + spread),
            "low": np.minimum(opening, close) * (1 - spread), "volume": rng.integers(90000, 950000, len(index)),
            "adj_close": close, "dividend": 0.0, "split": 0.0,
        })
        return frame.loc[frame["date"].between(start, end)]


def fetch_with_retry(provider, instrument, start, end):
    attempts = 3 if provider.source == "yahoo" else 1
    for attempt in range(attempts):
        try:
            return provider.fetch(instrument, start, end)
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Retry loop exhausted")


def ingest(engine, provider: PriceProvider, instrument: Instrument, start: str, end: str, *, now=None) -> dict:
    moment = now or datetime.now(timezone.utc)
    end = min(end, moment.date().isoformat())
    if not 0 <= (date.fromisoformat(end) - date.fromisoformat(start)).days <= MAX_DAYS:
        raise ValueError("Invalid ingestion window, maximum ten years")
    run_id = uuid4().hex
    acquired_at = moment.isoformat(timespec="seconds")
    with engine.begin() as conn:
        cursor = run(conn, """SELECT MAX(watermark) FROM pipeline_runs WHERE instrument_id = :id
            AND source = :source AND status = 'success'""", id=instrument.id, source=provider.source).scalar()
        run(conn, """INSERT INTO pipeline_runs (id, instrument_id, source, started_at, status)
            VALUES (:run_id, :id, :source, :at, 'running')""", run_id=run_id, id=instrument.id,
            source=provider.source, at=acquired_at)
    report = None
    try:
        if cursor and provider.source == "yahoo" and end >= cursor:
            start = max(start, (date.fromisoformat(cursor) - timedelta(days=7)).isoformat())
        schedule = sessions(instrument, start, end)
        schedule = schedule.loc[schedule.market_close <= moment]
        if schedule.empty:
            raise ValueError("No completed exchange sessions in the requested interval")
        raw = fetch_with_retry(provider, instrument, start, schedule.index[-1].date().isoformat())
        bars, report = validate_bars(raw, schedule.index, instrument.timezone)
        report["expected_last_session"] = schedule.index[-1].date().isoformat()
        report["fresh"] = report["last_session"] == report["expected_last_session"]
        if bars.empty:
            raise ValueError("No valid bars in response")
        records = []
        for bar in bars.to_dict("records"):
            session = bar.pop("date")
            records.append({
                **{key: None if pd.isna(bar.get(key)) else bar[key]
                   for key in ("open", "high", "low", "close", "adj_close", "dividend", "split")},
                "volume": int(bar["volume"]), "id": instrument.id, "session": session.date().isoformat(),
                "close_at": schedule.loc[session, "market_close"].isoformat(timespec="seconds"),
                "source": provider.source, "at": acquired_at, "version": PROCESSING_VERSION,
            })
        from sqlalchemy import text

        with engine.begin() as conn:
            if conn.dialect.name == "postgresql":
                run(conn, "SELECT pg_advisory_xact_lock(hashtext(:id))", id=instrument.id)
            existing = run(conn, """SELECT DISTINCT source FROM market_prices
                WHERE instrument_id = :id AND source <> :source LIMIT 1""",
                id=instrument.id, source=provider.source).scalar()
            if existing:
                raise ValueError("Use a separate database when changing a dataset's price source")
            conn.execute(text("""INSERT INTO market_prices (
                instrument_id, session_date, open, high, low, close, volume, adj_close, dividend, split,
                close_at, source, acquired_at, processing_version) VALUES (
                :id, :session, :open, :high, :low, :close, :volume, :adj_close, :dividend, :split,
                :close_at, :source, :at, :version)
                ON CONFLICT (instrument_id, session_date) DO UPDATE SET open=excluded.open, high=excluded.high,
                low=excluded.low, close=excluded.close, volume=excluded.volume, adj_close=excluded.adj_close,
                dividend=excluded.dividend, split=excluded.split, close_at=excluded.close_at,
                acquired_at=excluded.acquired_at, processing_version=excluded.processing_version
                WHERE market_prices.source = excluded.source AND market_prices.acquired_at <= excluded.acquired_at
                AND (market_prices.open <> excluded.open OR market_prices.high <> excluded.high
                    OR market_prices.low <> excluded.low OR market_prices.close <> excluded.close
                    OR market_prices.volume <> excluded.volume OR market_prices.adj_close IS DISTINCT FROM excluded.adj_close
                    OR market_prices.dividend IS DISTINCT FROM excluded.dividend OR market_prices.split IS DISTINCT FROM excluded.split
                    OR market_prices.close_at <> excluded.close_at OR market_prices.processing_version <> excluded.processing_version)
                """), records)
            finish(conn, run_id, "success", report, max(cursor or "", report["last_session"]))
        return {"status": "success", "run_id": run_id, **report}
    except Exception as error:
        log.warning("ingestion_failed run=%s instrument=%s type=%s", run_id, instrument.id, type(error).__name__)
        with engine.begin() as conn:
            finish(conn, run_id, "failed", report, error=type(error).__name__)
        return {"status": "failed", "run_id": run_id, "error": type(error).__name__}


def finish(conn, run_id, status, report, watermark=None, error=None):
    run(conn, """UPDATE pipeline_runs SET status=:status, finished_at=:at,
        watermark=:watermark, error=:error WHERE id=:id""",
        status=status, at=utc_now(), watermark=watermark, error=error, id=run_id)
    if report is not None:
        run(conn, "INSERT INTO data_quality_reports VALUES (:id, :report)", id=run_id, report=dump(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "csv", "yahoo"], default="synthetic")
    parser.add_argument("--instrument", choices=CATALOG)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    if args.source != "synthetic" and not args.instrument:
        parser.error("Specify --instrument for CSV or Yahoo ingestion")
    if args.source == "csv" and not args.csv:
        parser.error("Specify --csv for CSV ingestion")
    if os.environ.get("FINSIGHT_MODE", "demo") == "demo" and args.source != "synthetic":
        parser.error("Set FINSIGHT_MODE=research to ingest non-demo data")
    engine = get_engine()
    migrate(engine)
    seed_catalog(engine)
    provider = {"synthetic": SyntheticPrices(), "csv": CSVPrices(args.csv), "yahoo": YahooPrices()}[args.source]
    instruments = [args.instrument] if args.instrument else [item for item in CATALOG if item.startswith("DEMO:")]
    start = args.start or (DEMO_START if args.source == "synthetic" else (date.today() - timedelta(days=730)).isoformat())
    end = args.end or (DEMO_END if args.source == "synthetic" else date.today().isoformat())
    results = [ingest(engine, provider, CATALOG[instrument], start, end) for instrument in instruments]
    print(dump(results))
    prune_operational_records(engine, (datetime.now(timezone.utc) - timedelta(days=120)).isoformat(timespec="seconds"))
    if any(result["status"] == "failed" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
