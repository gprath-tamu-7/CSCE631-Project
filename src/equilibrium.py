
"""
Exact unilateral-deviation regret and Nash equilibrium checker.
"""

from config.settings import ENDOWMENT
from src.game_engine import (
    validate_contributions,
    vcm_payoffs,
    provision_payoffs,
)


def evaluate_equilibrium(contributions, game_type, parameter):
    """
    game_type: "vcm" or "provision"
    parameter: MPCR for VCM, mechanism name for provision

    Returns individual regrets, maximum regret,
    and pure Nash equilibrium status.
    """
    validate_contributions(contributions)

    if game_type == "vcm":
        payoff_fn = lambda c: vcm_payoffs(c, parameter)
    elif game_type == "provision":
        payoff_fn = lambda c: provision_payoffs(c, parameter)
    else:
        raise ValueError(f"Unknown game type: {game_type}")

    original_payoffs = payoff_fn(contributions)
    individual_regrets = []

    for agent_idx in range(len(contributions)):
        current_payoff = original_payoffs[agent_idx]
        best_payoff = current_payoff

        # Try every possible unilateral contribution.
        for alternative in range(ENDOWMENT + 1):
            modified = contributions.copy()
            modified[agent_idx] = alternative

            alternative_payoff = payoff_fn(modified)[agent_idx]
            best_payoff = max(best_payoff, alternative_payoff)

        individual_regrets.append(best_payoff - current_payoff)

    max_regret = max(individual_regrets)

    return {
        "individual_regrets": individual_regrets,
        "max_regret": max_regret,
        "is_nash": max_regret <= 1e-9,
    }
