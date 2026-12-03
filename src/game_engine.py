"""
Validates contribution profiles and calculates payoffs for:
- Part A: Voluntary Contributions Mechanism (VCM)
- Part B: Provision-point mechanisms

All experiment parameters are read from config/settings.py.
"""

import math

from config import settings


def validate_contributions(contributions):
    """Validate the number, type, and range of contributions."""
    if len(contributions) != settings.NUM_AGENTS:
        raise ValueError(
            f"Expected {settings.NUM_AGENTS} contributions."
        )

    for contribution in contributions:
        if type(contribution) is not int:
            raise ValueError("Contributions must be integers.")

        if not 0 <= contribution <= settings.ENDOWMENT:
            raise ValueError(
                "Contributions must be between "
                f"0 and {settings.ENDOWMENT}."
            )


def vcm_payoffs(contributions, mpcr):
    """
    Calculate VCM payoffs.

    payoff_i = endowment - contribution_i
               + mpcr * total_contributions
    """
    validate_contributions(contributions)

    if isinstance(mpcr, bool):
        raise ValueError("MPCR must be numeric.")

    try:
        mpcr = float(mpcr)
    except (TypeError, ValueError) as exc:
        raise ValueError("MPCR must be numeric.") from exc

    if not math.isfinite(mpcr) or not 0 <= mpcr <= 1:
        raise ValueError("MPCR must be between 0 and 1.")

    total = sum(contributions)

    return [
        settings.ENDOWMENT - contribution + mpcr * total
        for contribution in contributions
    ]


def provision_payoffs(contributions, mechanism):
    """
    Calculate provision-point payoffs.

    Retained:
        Contributions are lost if funding fails.

    Refund:
        Contributions are returned if funding fails.

    Refund plus rebate:
        Contributions are returned if funding fails.
        Excess contributions are rebated proportionally on success.
    """
    validate_contributions(contributions)

    if mechanism not in settings.MECHANISMS:
        raise ValueError(f"Unknown mechanism: {mechanism}")

    refundable_mechanisms = {
        settings.MECHANISM_REFUND,
        settings.MECHANISM_REFUND_REBATE,
    }

    implemented_mechanisms = {
        settings.MECHANISM_RETAINED,
        *refundable_mechanisms,
    }

    if mechanism not in implemented_mechanisms:
        raise ValueError(
            f"No payoff implementation for mechanism: {mechanism}"
        )

    total = sum(contributions)
    threshold = settings.FUNDING_THRESHOLD
    funded = total >= threshold

    benefit = (
        settings.PROVISION_BENEFIT_MULTIPLIER
        * min(total, threshold)
        if funded
        else 0
    )

    payoffs = []

    for contribution in contributions:
        payoff = settings.ENDOWMENT - contribution + benefit

        if not funded and mechanism in refundable_mechanisms:
            payoff += contribution

        if (
            funded
            and mechanism == settings.MECHANISM_REFUND_REBATE
            and total > 0
        ):
            excess = total - threshold
            payoff += (contribution / total) * excess

        payoffs.append(payoff)

    return payoffs