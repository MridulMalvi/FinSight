"""Opt-in checks that contact operator-configured external services."""
import os

import pytest

from api.research_assistant import ask_openrouter
from api.research_security import validate_supabase_token


pytestmark = pytest.mark.skipif(os.environ.get("FINSIGHT_RUN_LIVE_TESTS") != "true",
                               reason="Opt-in live service tests are disabled")


def test_supabase_live_user():
    token = os.environ.get("FINSIGHT_TEST_SUPABASE_TOKEN")
    if not token:
        pytest.skip("No Supabase user token supplied")
    assert validate_supabase_token(token)


def test_openrouter_live_free_request():
    if not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip("No OpenRouter key supplied")
    content, model = ask_openrouter("Describe the supplied synthetic observation.",
                                   [{"id": "test", "timestamp": "2025-01-02", "latest_close": 100}], demo=True)
    assert content and model
