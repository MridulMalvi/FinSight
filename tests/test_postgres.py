"""Opt-in integration against a dedicated, disposable PostgreSQL database."""
import os

import pytest

from database.research import connect, migrate, run
from pipelines.catalog import seed_catalog
from pipelines.demo import seed
from pipelines.market import CATALOG, SyntheticPrices, ingest


@pytest.mark.skipif(not os.environ.get("FINSIGHT_TEST_POSTGRES_URL"), reason="Dedicated PostgreSQL test DSN not configured")
def test_postgres_migrations_upsert_and_api(monkeypatch):
    from fastapi.testclient import TestClient
    from api.v2 import app

    url = os.environ["FINSIGHT_TEST_POSTGRES_URL"]
    monkeypatch.setenv("FINSIGHT_DATABASE_URL", url)
    monkeypatch.setenv("FINSIGHT_MODE", "demo")
    engine = connect(url)
    migrate(engine)
    seed_catalog(engine)
    with engine.connect() as conn:
        assert run(conn, """SELECT relrowsecurity FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname='finsight' AND c.relname='watchlists'""").scalar_one() is True
    for _ in range(2):
        assert ingest(engine, SyntheticPrices(), CATALOG["DEMO:ATLAS"], "2025-09-01", "2025-09-05")["accepted"] == 4
    with engine.connect() as conn:
        assert run(conn, """SELECT COUNT(*) FROM market_prices WHERE instrument_id='DEMO:ATLAS'
            AND session_date BETWEEN '2025-09-01' AND '2025-09-05'""").scalar_one() == 4
    assert seed(engine)["training_run"]
    with TestClient(app) as client:
        assert client.get("/api/v2/evaluation").status_code == 200
        assert len(client.get("/api/v2/predictions/DEMO:ATLAS").json()["items"]) == 4
