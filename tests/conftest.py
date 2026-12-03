import pytest
from config import settings


@pytest.fixture(autouse=True)
def four_agent_config(monkeypatch):
    monkeypatch.setattr(settings, "NUM_AGENTS", 4)
    monkeypatch.setattr(settings, "FUNDING_THRESHOLD", 48)