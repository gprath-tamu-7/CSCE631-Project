import pytest

from config import settings
from src.game_engine import vcm_payoffs, provision_payoffs
from src.equilibrium import evaluate_equilibrium


@pytest.fixture(autouse=True)
def ten_agent_config(four_agent_config, monkeypatch):
    monkeypatch.setattr(settings, "NUM_AGENTS", 10)
    monkeypatch.setattr(settings, "FUNDING_THRESHOLD", 120)


@pytest.mark.parametrize("mpcr", [0.3, 0.5, 0.75])
def test_vcm_zero_is_nash(mpcr):
    result = evaluate_equilibrium([0] * 10, "vcm", mpcr)
    assert result["is_nash"]


def test_vcm_payoffs():
    assert vcm_payoffs([10] * 10, 0.5) == [60] * 10


@pytest.mark.parametrize(
    "mechanism",
    ["retained", "refund", "refund_rebate"]
)
def test_provision_funding(mechanism):
    assert provision_payoffs(
        [12] * 10, mechanism
    ) == [68] * 10


@pytest.mark.parametrize(
    "mechanism",
    ["retained", "refund", "refund_rebate"]
)
def test_provision_nash(mechanism):
    result = evaluate_equilibrium(
        [12] * 10, "provision", mechanism
    )
    assert result["is_nash"]


def test_refund_rebate_zero_is_nash():
    result = evaluate_equilibrium(
        [0] * 10, "provision", "refund_rebate"
    )
    assert result["is_nash"]


def test_refund_rebate_excess():
    assert provision_payoffs(
        [15] * 10, "refund_rebate"
    ) == [68] * 10