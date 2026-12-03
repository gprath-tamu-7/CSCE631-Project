
import pytest

from src.game_engine import vcm_payoffs, provision_payoffs


def test_vcm():
    contributions = [10, 10, 10, 0]

    payoffs = vcm_payoffs(contributions, 0.5)

    assert payoffs == [25, 25, 25, 35]


def test_vcm_zero_contributions():
    payoffs = vcm_payoffs([0, 0, 0, 0], 0.3)

    assert payoffs == [20, 20, 20, 20]


def test_retained_failure():
    payoffs = provision_payoffs(
        [10, 10, 10, 10],
        "retained"
    )

    assert payoffs == [10, 10, 10, 10]


def test_refund_failure():
    payoffs = provision_payoffs(
        [10, 10, 10, 10],
        "refund"
    )

    assert payoffs == [20, 20, 20, 20]


def test_funding_success():
    # Total = 48, exactly at funding threshold
    payoffs = provision_payoffs(
        [12, 12, 12, 12],
        "retained"
    )

    assert payoffs == [32, 32, 32, 32]


def test_refund_rebate():
    # Total = 60, excess = 12
    # Each agent receives a rebate of 3
    payoffs = provision_payoffs(
        [15, 15, 15, 15],
        "refund_rebate"
    )

    assert payoffs == [32, 32, 32, 32]


def test_invalid_contribution():
    with pytest.raises(ValueError):
        vcm_payoffs([10, 21, 5, 0], 0.5)


def test_invalid_mechanism():
    with pytest.raises(ValueError):
        provision_payoffs([10, 10, 10, 10], "unknown")
