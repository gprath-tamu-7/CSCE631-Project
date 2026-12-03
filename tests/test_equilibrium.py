
import pytest

from src.equilibrium import evaluate_equilibrium


def test_vcm_zero_is_nash():
    result = evaluate_equilibrium(
        [0, 0, 0, 0], "vcm", 0.5
    )
    assert result["is_nash"]
    assert result["max_regret"] == pytest.approx(0)


def test_vcm_positive_contributions_not_nash():
    result = evaluate_equilibrium(
        [10, 10, 10, 10], "vcm", 0.5
    )
    assert not result["is_nash"]
    assert result["max_regret"] == pytest.approx(5)


def test_provision_retained_zero_is_nash():
    result = evaluate_equilibrium(
        [0, 0, 0, 0], "provision", "retained"
    )
    assert result["is_nash"]


def test_provision_refund_zero_is_nash():
    result = evaluate_equilibrium(
        [0, 0, 0, 0], "provision", "refund"
    )
    assert result["is_nash"]


def test_provision_exact_threshold():
    result = evaluate_equilibrium(
        [12, 12, 12, 12], "provision", "refund"
    )
    assert result["is_nash"]


def test_invalid_game_type():
    with pytest.raises(ValueError):
        evaluate_equilibrium(
            [0, 0, 0, 0], "invalid", 0.5
        )
