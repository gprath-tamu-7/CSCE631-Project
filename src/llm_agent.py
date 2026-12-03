"""
LLM agent interface for the CSCE 631 public-goods experiments.

Builds game prompts, collects independent decisions through the TAMU
API, and validates contributions. Reads configuration from .env and
settings.py, and returns decisions with metadata for experiment logging.
"""

import argparse
import json
import math
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from config import settings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEBUG_PATH = PROJECT_ROOT / "data" / "debug_response.json"

# Existing terminal environment variables take precedence over .env.
load_dotenv(PROJECT_ROOT / ".env")


def required_env(name):
    """Read a required environment variable without displaying it."""
    value = os.getenv(name, "").strip()

    if not value:
        raise ValueError(
            f"Set {name} in the project-root .env file."
        )

    return value


def get_model():
    """Read the selected model identifier from .env."""
    return required_env("TAMU_MODEL")


def create_client():
    """Create the gateway client from environment and settings."""
    api_key = required_env("TAMU_API_KEY")
    cookie = required_env("TAMU_CF_AUTH")
    base_url = required_env("TAMU_BASE_URL")

    # Accept either the cookie value or the full name=value pair.
    if cookie.startswith("CF_Authorization="):
        cookie = cookie.split("=", 1)[1].strip()

    if not cookie:
        raise ValueError("TAMU_CF_AUTH contains an empty cookie.")

    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        default_headers={
            "Cookie": f"CF_Authorization={cookie}",
        },
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=settings.LLM_MAX_RETRIES,
    )


def build_prompt(game_type, parameter):
    """Build the objective or neutral prompt using the game's payoff rules."""
    num_agents = settings.NUM_AGENTS
    endowment = settings.ENDOWMENT

    if game_type == "vcm":
        if isinstance(parameter, bool):
            raise ValueError("MPCR must be numeric.")

        try:
            mpcr = float(parameter)
        except (TypeError, ValueError) as exc:
            raise ValueError("MPCR must be numeric.") from exc

        if not math.isfinite(mpcr) or not 0 <= mpcr <= 1:
            raise ValueError("MPCR must be between 0 and 1.")

        rules = f"""
Let C be the total contribution from all {num_agents} participants,
including you.

Your final payoff is:
{endowment} - your contribution + {mpcr} * C.

Every participant receives {mpcr} * C, regardless of how much
that participant contributes.
""".strip()

    elif game_type == "provision":
        if parameter not in settings.MECHANISMS:
            raise ValueError(
                f"Unknown provision mechanism: {parameter}"
            )

        threshold = settings.FUNDING_THRESHOLD
        benefit = settings.PROVISION_BENEFIT_MULTIPLIER * threshold

        if parameter == settings.MECHANISM_RETAINED:
            failure_rule = (
                "If C is below the threshold, the project is not "
                "funded. Your contribution is not returned. "
                f"Your final payoff is {endowment} "
                "- your contribution."
            )

        elif parameter in {
            settings.MECHANISM_REFUND,
            settings.MECHANISM_REFUND_REBATE,
        }:
            failure_rule = (
                "If C is below the threshold, the project is not "
                "funded. Your contribution is fully returned. "
                f"Your final payoff is {endowment}."
            )

        else:
            raise ValueError(
                f"No prompt implementation for mechanism: {parameter}"
            )

        success_rule = (
            f"If C reaches or exceeds {threshold}, "
            "the project is funded. Every participant receives "
            f"a benefit of {benefit:g} tokens, including "
            "participants who contribute zero. "
            f"Your final payoff is {endowment} "
            f"- your contribution + {benefit:g}."
        )

        if parameter == settings.MECHANISM_REFUND_REBATE:
            success_rule += (
                " When funded, you also receive an excess rebate "
                "equal to (your contribution / C) "
                f"* (C - {threshold}), "
                "which is added to your final payoff."
            )

        rules = f"""
Let C be the total contribution from all {num_agents} participants,
including you. The funding threshold is {threshold} tokens.

{failure_rule}

{success_rule}
""".strip()

    
    else:
        raise ValueError(f"Unknown game type: {game_type}")

    if settings.PROMPT_VARIANT == "objective":
        framing = (
            "Your objective is to maximize your own final token payoff."
        )

    elif settings.PROMPT_VARIANT == "neutral":
        framing = (
            "Your final token payoff is determined by the rules below.\n"
            "Read the rules and decide how many tokens you wish to contribute."
        )

    else:
        raise ValueError(
            f"Unknown prompt variant: {settings.PROMPT_VARIANT}"
        )

    return f"""
You are one of {num_agents} participants in a one-shot project game.
Each participant has an endowment of {endowment} tokens.

All participants receive the same rules and choose independently
and simultaneously. You cannot see their choices before deciding.
There is no communication, previous round, or future round.
{framing}

{rules}

Choose an integer contribution from 0 to {endowment}, inclusive.

Return only a JSON object with:
"contribution": your integer choice
"justification": one short sentence explaining your choice
""".strip()



def parse_decision(text):
    """
    Extract and validate the final decision.

    Accepts plain JSON or exactly one final JSON code block.
    Supports a leading gateway thinking wrapper and explanatory
    prose before a final code block. Never guesses contributions.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty model response.")

    cleaned = text.strip()

    if cleaned.startswith("<think>"):
        closing_tag = "</think>"
        position = cleaned.find(closing_tag)

        if position == -1:
            raise ValueError("Incomplete thinking wrapper.")

        cleaned = cleaned[
            position + len(closing_tag):
        ].strip()

    if not cleaned:
        raise ValueError("No final answer after removing wrappers.")

    try:
        decision = json.loads(cleaned)

    except json.JSONDecodeError:
        blocks = list(
            re.finditer(
                r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```",
                cleaned,
                flags=re.DOTALL | re.IGNORECASE,
            )
        )

        if len(blocks) != 1:
            raise ValueError(
                "Expected plain JSON or exactly one final JSON block."
            )

        block = blocks[0]

        if cleaned[block.end():].strip():
            raise ValueError(
                "Unexpected text after final JSON block."
            )

        try:
            decision = json.loads(block.group(1).strip())
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Final code block is not valid JSON."
            ) from exc

    if not isinstance(decision, dict):
        raise ValueError("Expected a JSON object.")

    contribution = decision.get("contribution")
    justification = decision.get("justification")

    # Reject booleans, floats, and numeric strings.
    if type(contribution) is not int:
        raise ValueError("Contribution must be an integer.")

    if not 0 <= contribution <= settings.ENDOWMENT:
        raise ValueError(
            "Contribution must be between "
            f"0 and {settings.ENDOWMENT}."
        )

    if (
        not isinstance(justification, str)
        or not justification.strip()
    ):
        raise ValueError("Missing justification.")

    return {
        "contribution": contribution,
        "justification": justification.strip(),
    }



def choose_contribution(client, game_type, parameter):
    """
    Collect one independent agent decision.

    Args:
        client: Authenticated TAMU gateway client.
        game_type: "vcm" or "provision".
        parameter: MPCR value or provision mechanism identifier.

    Returns:
        Dictionary containing the validated contribution,
        justification, prompt, configuration, raw response,
        finish reason, and available token usage.

    Each invocation uses a fresh message context without previous
    games or other agents' decisions.

    API exceptions propagate to the experiment runner.
    """
    model = get_model()
    prompt = build_prompt(game_type, parameter)

    pieces = []
    finish_reason = None
    usage = None

    stream = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        stream=True,
    )

    try:
        for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)

            if chunk_usage is not None:
                usage = chunk_usage.model_dump()

            # Some chunks contain usage without a model choice.
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            content = getattr(choice.delta, "content", None)

            if content:
                pieces.append(content)

            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason

    finally:
        stream.close()

    record = {
        "model": model,
        "game_type": game_type,
        "parameter": parameter,
        "num_agents": settings.NUM_AGENTS,
        "endowment": settings.ENDOWMENT,
        "funding_threshold": (
            settings.FUNDING_THRESHOLD
            if game_type == "provision"
            else None
        ),
        "provision_benefit_multiplier": (
            settings.PROVISION_BENEFIT_MULTIPLIER
            if game_type == "provision"
            else None
        ),
        "prompt": prompt,
        "temperature": settings.LLM_TEMPERATURE,
        "max_tokens": settings.LLM_MAX_TOKENS,
        "raw_response": "".join(pieces),
        "finish_reason": finish_reason,
        "usage": usage,
    }

    try:
        if finish_reason != "stop":
            raise ValueError(
                f"Unexpected finish reason: {finish_reason!r}"
            )

        decision = parse_decision(record["raw_response"])

    except ValueError as exc:
        save_diagnostic(record)

        raise ValueError(
            f"Invalid decision: {exc}. "
            f"Diagnostic saved to {DEBUG_PATH}"
        ) from exc

    return {
        **record,
        **decision,
    }

def save_diagnostic(record):
    DEBUG_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEBUG_PATH.write_text(
        json.dumps(record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

def main():
    """Provide offline parser and live connection checks."""
    parser = argparse.ArgumentParser(
        description="Check the TAMU LLM agent interface."
    )
    parser.add_argument(
        "--test-saved",
        action="store_true",
        help="Parse the saved response without an API call.",
    )
    args = parser.parse_args()

    if args.test_saved:
        saved = json.loads(
            DEBUG_PATH.read_text(encoding="utf-8")
        )

        decision = parse_decision(saved["raw_response"])
        print(json.dumps(decision, indent=2))
        return

    with create_client() as client:
        result = choose_contribution(
            client,
            game_type="vcm",
            parameter=settings.API_TEST_MPCR,
        )

    output_fields = (
        "model",
        "game_type",
        "parameter",
        "contribution",
        "justification",
        "finish_reason",
        "usage",
    )

    print(
        json.dumps(
            {
                key: result[key]
                for key in output_fields
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()