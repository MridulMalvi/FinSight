from datetime import datetime, timezone

from fastapi.testclient import TestClient
import pytest

from api import research_assistant, research_security
from api.v2 import app
from database.research import get_engine, run
from pipelines.catalog import CATALOG
from pipelines.market import SyntheticPrices, ingest


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FINSIGHT_DATABASE_URL", f"sqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("FINSIGHT_MODE", "demo")
    monkeypatch.setenv("FINSIGHT_HOSTED", "false")
    monkeypatch.setenv("FINSIGHT_MIGRATE_ON_START", "true")
    monkeypatch.setattr(research_security, "validate_supabase_token", lambda token: token)
    with TestClient(app) as test_client:
        ingest(get_engine(), SyntheticPrices(), CATALOG["DEMO:ATLAS"], "2025-06-01", "2025-09-01",
               now=datetime(2025, 9, 2, tzinfo=timezone.utc))
        yield test_client


def test_catalog_instrument_and_history(client):
    catalog = client.get("/api/v2/instruments")
    assert catalog.status_code == 200
    assert catalog.json()["mode"] == "demo"
    assert len(client.get("/api/v2/market/DEMO:ATLAS?limit=4").json()["items"]) == 4
    assert client.get("/api/v2/market/DOES:NOTEXIST").status_code == 404
    assert client.get("/api/v2/market/XNSE:BEL").status_code == 404
    assert client.get("/api/v2/market/DEMO:ATLAS?limit=2000").status_code == 422
    assert client.get("/api/v2/evaluation").status_code == 200
    assert client.get("/api/v2/indicators/DEMO:ATLAS").status_code == 200


def test_watchlist_is_private_and_admin_is_protected(client):
    first = {"Authorization": "Bearer first-account-token"}
    second = {"Authorization": "Bearer second-account-token"}
    assert client.get("/api/v2/watchlist").status_code == 401
    assert client.put("/api/v2/watchlist/DEMO:ATLAS", headers=first).status_code == 200
    assert not client.get("/api/v2/watchlist", headers=second).json()["items"]
    assert client.delete("/api/v2/watchlist/DEMO:ATLAS", headers=second).status_code == 200
    assert len(client.get("/api/v2/watchlist", headers=first).json()["items"]) == 1
    assert client.post("/api/v2/admin/rollback/5", headers=first).status_code == 403
    assert client.get("/api/v2/watchlist", headers=first).headers["cache-control"] == "no-store"
    with get_engine().begin() as conn:
        run(conn, "UPDATE instruments SET active=FALSE WHERE id='DEMO:ATLAS'")
    assert client.get("/api/v2/market/DEMO:ATLAS").status_code == 404


def test_openrouter_endpoint_and_zero_price_routing(client, monkeypatch):
    calls = []
    monkeypatch.setenv("OPENROUTER_API_KEY", "placeholder")
    monkeypatch.setenv("OPENROUTER_MODEL", "paid-provider/example")
    monkeypatch.setenv("FREE_ONLY_MODE", "true")

    class Result:
        def raise_for_status(self):
            return None

        def json(self):
            return {"model": "toy:free", "choices": [{"message": {"content": "Grounded interpretation"}}]}

    def post(url, **kwargs):
        calls.append((url, kwargs["json"]))
        return Result()

    monkeypatch.setattr(research_assistant.httpx, "post", post)
    headers = {"Authorization": "Bearer first-account-token"}
    body = {"question": "Compare recent historical close data", "instruments": ["DEMO:ATLAS"]}
    for _ in range(8):
        response = client.post("/api/v2/assistant", headers=headers, json=body)
        assert response.status_code == 200
        assert response.json()["measured_context"][0]["source"] == "synthetic"
    assert client.post("/api/v2/assistant", headers=headers, json=body).status_code == 429
    assert len(calls) == 8
    for url, payload in calls:
        assert url == research_assistant.ROUTER_URL
        assert payload["model"] == "openrouter/free"
        assert payload["provider"]["max_price"] == {"prompt": 0, "completion": 0, "request": 0}
        assert "models" not in payload
