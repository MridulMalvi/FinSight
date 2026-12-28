"""Database access shared by the offline jobs and the v2 API."""
import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Connection, Engine, create_engine, event, text

MIGRATIONS = Path(__file__).resolve().parent / "migrations"
load_dotenv(MIGRATIONS.parents[1] / ".env")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dump(value) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def run(conn: Connection, sql: str, **params):
    return conn.execute(text(sql), params)


@lru_cache(maxsize=4)
def connect(url: str) -> Engine:
    if url.startswith(("postgres://", "postgresql://")):
        url = "postgresql+psycopg://" + url.split("://", 1)[1]
    if url.startswith("sqlite:"):
        engine = create_engine(url)

        @event.listens_for(engine, "connect")
        def configure_sqlite(dbapi_connection, _record):
            dbapi_connection.execute("PRAGMA foreign_keys=ON")

        return engine
    if not url.startswith("postgresql+psycopg://"):
        raise ValueError("FinSight v2 supports SQLite and PostgreSQL")
    return create_engine(
        url, pool_pre_ping=True, pool_size=2, max_overflow=1, pool_timeout=8,
        connect_args={"connect_timeout": 8, "options": "-c statement_timeout=8000 -c search_path=finsight"},
    )


def get_engine() -> Engine:
    url = os.environ.get("FINSIGHT_DATABASE_URL", "sqlite:///finsight-v2.db")
    if os.environ.get("FINSIGHT_HOSTED") == "true" and not url.startswith(("postgresql", "postgres://")):
        raise RuntimeError("Hosted mode requires a persistent PostgreSQL database")
    return connect(url)


def migrate(engine: Engine) -> None:
    with engine.begin() as conn:
        postgres = conn.dialect.name == "postgresql"
        if postgres:
            run(conn, "SELECT pg_advisory_xact_lock(61239021)")
            run(conn, "CREATE SCHEMA IF NOT EXISTS finsight")
            run(conn, "REVOKE ALL ON SCHEMA finsight FROM PUBLIC")
        run(conn, "CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)")
        applied = set(run(conn, "SELECT version FROM schema_migrations").scalars())
        for path in sorted(MIGRATIONS.glob("*.sql")):
            if path.name in applied:
                continue
            for statement in path.read_text(encoding="utf-8").split(";"):
                if statement.strip():
                    run(conn, statement)
            run(conn, "INSERT INTO schema_migrations VALUES (:version, :applied)", version=path.name, applied=utc_now())
        if postgres:
            # Access through FastAPI uses the schema owner. Direct clients receive no grants.
            for table in ("users", "watchlists", "alerts", "user_feedback", "api_quotas"):
                run(conn, f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")


def prune_operational_records(engine: Engine, before: str) -> None:
    """Trim ephemeral records while retaining the newest successful cursor per feed."""
    with engine.begin() as conn:
        run(conn, """DELETE FROM pipeline_runs WHERE started_at < :before
            AND (status != 'success' OR EXISTS (
                SELECT 1 FROM pipeline_runs newer WHERE newer.instrument_id = pipeline_runs.instrument_id
                AND newer.source = pipeline_runs.source AND newer.status = 'success'
                AND newer.finished_at > pipeline_runs.finished_at))""", before=before)
        run(conn, "DELETE FROM api_quotas WHERE period < :day", day=before[:10])
        run(conn, "DELETE FROM inference_runs WHERE started_at < :before", before=before)
