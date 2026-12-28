"""Versioned FinSight research API."""
import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from api.research_assistant import Question, answer
from api.research_security import admin_user, current_user, use_quota
from database.research import get_engine, migrate, run, utc_now
from ml.research_data import get_bars
from ml.research_features import FEATURES, FEATURE_DEFINITIONS, FEATURE_VERSION, build_panel
from ml.research_monitor import diagnostics
from ml.research_registry import promote, rollback
from news.research import available_news, sentiment_windows
from pipelines.catalog import CATALOG, seed_catalog, sessions

PREFIX = "/api/v2"
logger = logging.getLogger(__name__)


def demo_mode():
    return os.environ.get("FINSIGHT_MODE", "demo") == "demo"


@asynccontextmanager
async def lifespan(app):
    app.state.capacity = asyncio.Semaphore(8)
    app.state.read_window = (-1, 0)
    if os.environ.get("FINSIGHT_MIGRATE_ON_START", "true") == "true":
        engine = get_engine()
        migrate(engine)
        seed_catalog(engine)
    yield


app = FastAPI(title="FinSight AI Research API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.environ.get(
        "FINSIGHT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",") if origin.strip() and "*" not in origin],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
    allow_credentials=False,
)


@app.middleware("http")
async def limit_concurrency(request: Request, call_next):
    if request.method == "GET" and request.url.path.startswith(PREFIX):
        minute = int(time.monotonic() // 60)
        last_minute, count = app.state.read_window
        count = count if last_minute == minute else 0
        if count >= 240:
            return JSONResponse({"detail": "Public read quota reached"}, status_code=429,
                                headers={"Retry-After": "60"})
        app.state.read_window = (minute, count + 1)
    if app.state.capacity.locked():
        return JSONResponse({"detail": "Service busy. Retry shortly."}, status_code=503,
                            headers={"Retry-After": "5"})
    async with app.state.capacity:
        response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path.startswith(PREFIX) and "Cache-Control" not in response.headers:
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(SQLAlchemyError)
async def handle_sql_error(_request, error):
    logger.error("database_error type=%s", type(error).__name__)
    return JSONResponse({"detail": "Data service temporarily unavailable"}, status_code=503)


@app.get("/health")
def health():
    with get_engine().connect() as conn:
        run(conn, "SELECT version FROM schema_migrations LIMIT 1")
    return {"status": "ok", "mode": "demo" if demo_mode() else "research", "free_only": True}


def scoped_id(conn, instrument):
    if instrument not in CATALOG or instrument.startswith("DEMO:") != demo_mode():
        raise HTTPException(404, "Instrument unavailable")
    active = run(conn, "SELECT active FROM instruments WHERE id=:id", id=instrument).scalar()
    if not active:
        raise HTTPException(404, "Instrument unavailable")
    return instrument


def records(result):
    return [dict(row) for row in result.mappings()]


def cached(response, seconds=60):
    response.headers["Cache-Control"] = f"public, max-age={seconds}, stale-while-revalidate=60"


def freshness(instrument, latest):
    if not latest:
        return "unavailable"
    if demo_mode():
        return "archived demo"
    moment = datetime.now(timezone.utc)
    exchange = sessions(CATALOG[instrument], (moment.date() - timedelta(days=14)).isoformat(), moment.date().isoformat())
    complete = exchange.loc[exchange.market_close <= moment]
    expected = complete.index[-1].date().isoformat() if len(complete) else None
    return "current" if expected and latest >= expected else "stale"


@app.get(f"{PREFIX}/instruments")
def instruments(response: Response):
    with get_engine().connect() as conn:
        rows = records(run(conn, """SELECT i.id,i.name,i.exchange,i.kind,i.currency,i.timezone,p.session_date,
            p.close,p.volume,p.close_at,p.acquired_at,p.source,
            (SELECT close FROM market_prices b WHERE b.instrument_id=i.id AND b.session_date<p.session_date
                ORDER BY b.session_date DESC LIMIT 1) AS previous_close FROM instruments i
            LEFT JOIN market_prices p ON p.instrument_id=i.id AND p.session_date=(
                SELECT MAX(q.session_date) FROM market_prices q WHERE q.instrument_id=i.id)
            WHERE i.active=TRUE AND (i.exchange='DEMO')=:demo ORDER BY i.kind,i.id""", demo=demo_mode()))
    for row in rows:
        prior = row.pop("previous_close")
        row["price_change"] = row["close"] / prior - 1 if prior else None
        row["freshness"] = freshness(row["id"], row["session_date"])
    cached(response)
    return {"mode": "demo" if demo_mode() else "research", "items": rows}


@app.get(f"{PREFIX}/market/{{instrument}}")
def market(instrument: str, response: Response, limit: int = Query(180, ge=2, le=520),
           before: str = Query("9999-12-31", pattern=r"^\d{4}-\d{2}-\d{2}$")):
    with get_engine().connect() as conn:
        scoped_id(conn, instrument)
        rows = records(run(conn, """SELECT session_date,open,high,low,close,volume,close_at,acquired_at,source,
            adj_close,dividend,split FROM market_prices WHERE instrument_id=:id AND session_date<:before
            ORDER BY session_date DESC LIMIT :limit""", id=instrument, before=before, limit=limit))
    cached(response)
    return {"instrument": instrument, "items": rows[::-1], "next_before": rows[-1]["session_date"] if len(rows) == limit else None}


@app.get(f"{PREFIX}/indicators/{{instrument}}")
def indicators(instrument: str, response: Response):
    with get_engine().connect() as conn:
        scoped_id(conn, instrument)
        bars = get_bars(conn, instrument).tail(300)
        benchmark_id = "DEMO:MARKET" if instrument.startswith("DEMO:") else (
            "XNSE:NIFTY50" if instrument.startswith("XNSE:") else "XNYS:SP500")
        benchmark = get_bars(conn, benchmark_id).tail(300) if benchmark_id != instrument else bars
    panel = build_panel(instrument, bars)
    values = {} if panel.empty else {key: float(value) if np.isfinite(value) else None
                                      for key, value in panel.loc[bars.session_date.iloc[-1], FEATURES].items()}
    comparison = None
    if not bars.empty and not benchmark.empty:
        matched = bars[["session_date", "close"]].merge(benchmark[["session_date", "close"]],
                                                       on="session_date", suffixes=("_instrument", "_benchmark")).tail(21)
        if len(matched) >= 2:
            comparison = {"benchmark": benchmark_id, "sessions": len(matched),
                          "start": matched.session_date.iloc[0], "end": matched.session_date.iloc[-1],
                          "instrument_return": float(matched.close_instrument.iloc[-1] / matched.close_instrument.iloc[0] - 1),
                          "benchmark_return": float(matched.close_benchmark.iloc[-1] / matched.close_benchmark.iloc[0] - 1)}
    cached(response)
    return {"version": FEATURE_VERSION, "definitions": FEATURE_DEFINITIONS, "values": values, "comparison": comparison,
            "session": bars.session_date.iloc[-1] if len(bars) else None}


@app.get(f"{PREFIX}/predictions/{{instrument}}")
def predictions(instrument: str, response: Response, limit: int = Query(40, ge=1, le=100),
                offset: int = Query(0, ge=0, le=3000), history: bool = False):
    with get_engine().connect() as conn:
        scoped_id(conn, instrument)
        filter_ = "" if demo_mode() or history else "AND c.version IS NOT NULL"
        rows = records(run(conn, f"""WITH ranked AS (SELECT p.session_date,p.forecast_at,p.target_session,p.model_version,
            p.threshold,p.down,p.neutral,p.up,p.contributions,p.reference_close,p.target_close_at,
            m.horizon,m.feature_version,m.eligible,o.label AS realized_label,o.realized_return,
            CASE WHEN c.version IS NULL THEN 'candidate' ELSE 'champion' END AS registry_status,
            ROW_NUMBER() OVER (PARTITION BY m.horizon ORDER BY p.forecast_at DESC,m.created_at DESC,p.model_version) AS rank
            FROM predictions p JOIN model_registry m ON m.version=p.model_version
            LEFT JOIN champions c ON c.version=p.model_version LEFT JOIN realized_outcomes o
            ON o.instrument_id=p.instrument_id AND o.session_date=p.session_date AND o.model_version=p.model_version
            WHERE p.instrument_id=:id {filter_}) SELECT * FROM ranked WHERE :history OR rank=1
            ORDER BY forecast_at DESC,horizon,rank LIMIT :limit OFFSET :offset""",
            id=instrument, history=history, limit=limit, offset=offset))
    for row in rows:
        row.pop("rank")
        row["explanation"] = json.loads(row.pop("contributions"))
        probs = np.array([row[k] for k in ("down", "neutral", "up")])
        row["normalized_entropy"] = float(-(probs * np.log(probs.clip(1e-12))).sum() / np.log(3))
        row["maximum_probability"] = float(probs.max())
    cached(response)
    return {"items": rows, "next_offset": offset + limit if len(rows) == limit else None}


@app.get(f"{PREFIX}/news/{{instrument}}")
def news(instrument: str, response: Response, limit: int = Query(30, ge=1, le=80),
         offset: int = Query(0, ge=0, le=1000)):
    with get_engine().connect() as conn:
        scoped_id(conn, instrument)
        cutoff = news_cutoff(conn, instrument)
        items = available_news(conn, instrument, cutoff, limit=limit, offset=offset)
    cached(response)
    return {"items": items, "next_offset": offset + limit if len(items) == limit else None, "as_of": cutoff}


def news_cutoff(conn, instrument):
    if demo_mode():
        return run(conn, "SELECT MAX(close_at) FROM market_prices WHERE instrument_id=:id", id=instrument).scalar() or utc_now()
    return utc_now()


@app.get(f"{PREFIX}/sentiment/{{instrument}}")
def sentiment(instrument: str, response: Response):
    with get_engine().connect() as conn:
        scoped_id(conn, instrument)
        result = sentiment_windows(conn, instrument, news_cutoff(conn, instrument))
    cached(response)
    return result


@app.get(f"{PREFIX}/evaluation")
def evaluation(response: Response, version: str | None = Query(None, pattern="^[a-f0-9]{18}-(1|5|10|20)d$")):
    with get_engine().connect() as conn:
        filter_ = "t.config LIKE :scope" if demo_mode() else "t.config NOT LIKE :scope"
        rows = records(run(conn, f"""SELECT m.version,m.horizon,m.feature_version,m.created_at,m.eligible,
            m.artifact,e.metrics,t.dataset_version,t.config, c.version AS champion
            FROM model_registry m JOIN evaluation_metrics e ON e.model_version=m.version
            JOIN training_runs t ON t.id=m.training_run_id LEFT JOIN champions c ON c.version=m.version
            WHERE e.scope='holdout' AND {filter_} AND (CAST(:version AS TEXT) IS NULL OR m.version=:version)
            ORDER BY m.created_at DESC,m.horizon LIMIT :limit""", version=version, scope="%DEMO:%", limit=1 if version else 16))
    for row in rows:
        artifact = json.loads(row.pop("artifact"))
        report = json.loads(row.pop("metrics"))
        row["importance"] = artifact["importance"]
        row["config"] = json.loads(row["config"])
        row["test"] = report["test"]
        row["periods"] = report["periods"]
        row["model"] = report["selected_portable_model"]
        if version:
            row["report"] = report
    cached(response, 180)
    return {"items": rows}


@app.get(f"{PREFIX}/backtests/{{instrument}}")
def backtests(instrument: str, response: Response):
    with get_engine().connect() as conn:
        scoped_id(conn, instrument)
        rows = records(run(conn, """SELECT b.id,b.model_version,b.created_at,b.result,m.horizon
            FROM backtest_runs b JOIN model_registry m ON m.version=b.model_version
            WHERE b.instrument_id=:id ORDER BY b.created_at DESC,b.id LIMIT 4""", id=instrument))
    for row in rows:
        row["simulation"] = json.loads(row.pop("result"))
    cached(response, 180)
    return {"items": rows}


@app.get(f"{PREFIX}/monitoring/{{instrument}}")
def monitoring(instrument: str, response: Response):
    with get_engine().connect() as conn:
        scoped_id(conn, instrument)
        result = diagnostics(conn, instrument)
    cached(response)
    return result


@app.get(f"{PREFIX}/watchlist")
def watchlist(user: dict = Depends(current_user)):
    with get_engine().connect() as conn:
        rows = records(run(conn, """SELECT i.id,i.name,i.kind,w.created_at FROM watchlists w
            JOIN instruments i ON i.id=w.instrument_id WHERE w.user_id=:user AND i.active=TRUE
            AND (i.exchange='DEMO')=:demo ORDER BY w.created_at DESC,i.id LIMIT 40""", user=user["id"], demo=demo_mode()))
    return {"items": rows}


@app.put(f"{PREFIX}/watchlist/{{instrument}}")
def add_watch(instrument: str, user: dict = Depends(current_user)):
    engine = get_engine()
    use_quota(engine, "account-write", [(user["id"], 60)])
    with engine.begin() as conn:
        scoped_id(conn, instrument)
        if conn.dialect.name == "postgresql":
            run(conn, "SELECT id FROM users WHERE id=:id FOR UPDATE", id=user["id"])
        count = run(conn, "SELECT COUNT(*) FROM watchlists WHERE user_id=:id", id=user["id"]).scalar()
        if count >= 40:
            raise HTTPException(409, "Watchlist is full")
        run(conn, """INSERT INTO watchlists VALUES (:user,:instrument,:at)
            ON CONFLICT (user_id,instrument_id) DO NOTHING""", user=user["id"], instrument=instrument, at=utc_now())
    return {"saved": True}


@app.delete(f"{PREFIX}/watchlist/{{instrument}}")
def delete_watch(instrument: str, user: dict = Depends(current_user)):
    engine = get_engine()
    use_quota(engine, "account-write", [(user["id"], 60)])
    with engine.begin() as conn:
        run(conn, "DELETE FROM watchlists WHERE user_id=:user AND instrument_id=:instrument",
            user=user["id"], instrument=instrument)
    return {"saved": False}


class Feedback(BaseModel):
    message: str = Field(min_length=3, max_length=1000)


@app.post(f"{PREFIX}/feedback", status_code=201)
def feedback(body: Feedback, user: dict = Depends(current_user)):
    engine = get_engine()
    use_quota(engine, "feedback", [(user["id"], 5)])
    with engine.begin() as conn:
        run(conn, "INSERT INTO user_feedback VALUES (:id,:user,:at,:message)", id=uuid4().hex,
            user=user["id"], at=utc_now(), message=body.message)
    return {"saved": True}


@app.post(f"{PREFIX}/assistant")
def assistant(body: Question, user: dict = Depends(current_user)):
    engine = get_engine()
    with engine.connect() as conn:
        for instrument in body.instruments:
            scoped_id(conn, instrument)
    return answer(engine, user["id"], body, demo=demo_mode())


@app.post(f"{PREFIX}/admin/promote/{{version}}")
def activate(version: str, user: dict = Depends(admin_user)):
    engine = get_engine()
    use_quota(engine, "model-activation", [(user["id"], 10)])
    try:
        promote(engine, version)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    return {"version": version, "promoted": True}


@app.post(f"{PREFIX}/admin/rollback/{{horizon}}")
def restore(horizon: int, user: dict = Depends(admin_user)):
    engine = get_engine()
    use_quota(engine, "model-activation", [(user["id"], 10)])
    try:
        rollback(engine, horizon)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    return {"horizon": horizon, "rolled_back": True}
