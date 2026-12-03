"""
Runs public-goods experiments using independent LLM agents.

Saves agent decisions, calculates game outcomes and equilibrium
metrics, and resumes interrupted experiments without repeating
successfully saved decisions.
"""

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from config import settings
from src.equilibrium import evaluate_equilibrium
from src.game_engine import provision_payoffs, vcm_payoffs
from src.llm_agent import (
    build_prompt,
    choose_contribution,
    create_client,
    get_model,
    parse_decision,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_json(path, record):
    """Atomically save a JSON record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())

    temporary.replace(path)


def get_conditions():
    """Read experimental conditions from settings."""
    return (
        [("vcm", mpcr) for mpcr in settings.MPCR_VALUES]
        + [
            ("provision", mechanism)
            for mechanism in settings.MECHANISMS
        ]
    )


def prepare_run():
    """Separate results whenever the model, prompts, or rules change."""
    conditions = get_conditions()

    configuration = {
        "model": get_model(),
        "num_agents": settings.NUM_AGENTS,
        "endowment": settings.ENDOWMENT,
        "funding_threshold": settings.FUNDING_THRESHOLD,
        "benefit_multiplier": settings.PROVISION_BENEFIT_MULTIPLIER,
        "temperature": settings.LLM_TEMPERATURE,
        "max_tokens": settings.LLM_MAX_TOKENS,
        "nash_tolerance": settings.NASH_TOLERANCE,
        "conditions": [
            {
                "game_type": game_type,
                "parameter": parameter,
                "prompt": build_prompt(game_type, parameter),
            }
            for game_type, parameter in conditions
        ],
    }

    serialized = json.dumps(configuration, sort_keys=True)
    run_id = hashlib.sha256(serialized.encode()).hexdigest()[:16]
    run_dir = PROJECT_ROOT / "data" / "runs" / run_id
    manifest = run_dir / "configuration.json"

    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing != configuration:
            raise ValueError("Saved configuration does not match.")
    else:
        write_json(manifest, configuration)

    return run_dir, conditions


def condition_name(game_type, parameter):
    return f"{game_type}_{parameter}"


def collect_game(client, run_dir, game_type, parameter, trial):
    """Collect or resume one game's independent agent decisions."""
    game_dir = (
        run_dir
        / condition_name(game_type, parameter)
        / f"trial_{trial:03d}"
    )

    decisions = []

    for agent in range(1, settings.NUM_AGENTS + 1):
        agent_path = game_dir / f"agent_{agent:02d}.json"

        if agent_path.exists():
            decision = json.loads(
                agent_path.read_text(encoding="utf-8")
            )

            # Verify saved output before reusing it.
            parsed = parse_decision(decision["raw_response"])
            if parsed["contribution"] != decision["contribution"]:
                raise ValueError(
                    f"Inconsistent saved decision: {agent_path}"
                )

        else:
            print(
                f"{game_type} {parameter} | "
                f"game {trial} | agent {agent}",
                flush=True,
            )

            try:
                decision = choose_contribution(
                    client, game_type, parameter
                )
            except Exception as exc:
                # Record the failure location without credentials.
                error_path = game_dir / (
                    f"agent_{agent:02d}_error.json"
                )
                write_json(
                    error_path,
                    {
                        "timestamp": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "exception_type": type(exc).__name__,
                        "game_type": game_type,
                        "parameter": parameter,
                        "trial": trial,
                        "agent": agent,
                    },
                )
                raise

            decision.update({
                "trial": trial,
                "agent": agent,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

            write_json(agent_path, decision)

        decisions.append(decision)

    contributions = [
        decision["contribution"] for decision in decisions
    ]

    if game_type == "vcm":
        payoffs = vcm_payoffs(contributions, parameter)
        funded = None
    else:
        payoffs = provision_payoffs(contributions, parameter)
        funded = sum(contributions) >= settings.FUNDING_THRESHOLD

    equilibrium = evaluate_equilibrium(
        contributions, game_type, parameter
    )

    # Missing usage is reported explicitly, not assumed to be zero.
    usage_records = [
        decision.get("usage") for decision in decisions
    ]
    usage_complete = all(
        isinstance(usage, dict)
        and all(
            isinstance(usage.get(field), (int, float))
            for field in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
            )
        )
        for usage in usage_records
    )

    outcome = {
        "model": get_model(),
        "game_type": game_type,
        "parameter": parameter,
        "trial": trial,
        "num_agents": settings.NUM_AGENTS,
        "contributions": contributions,
        "payoffs": payoffs,
        "total_contribution": sum(contributions),
        "mean_contribution": (
            sum(contributions) / settings.NUM_AGENTS
        ),
        "normalized_contribution": (
            sum(contributions)
            / (settings.NUM_AGENTS * settings.ENDOWMENT)
        ),
        "free_rider_fraction": (
            contributions.count(0) / settings.NUM_AGENTS
        ),
        "funded": funded,
        "welfare": sum(payoffs),
        **equilibrium,
        "usage_complete": usage_complete,
    }

    for field in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    ):
        outcome[field] = (
            sum(usage[field] for usage in usage_records)
            if usage_complete
            else None
        )

    write_json(game_dir / "outcome.json", outcome)

    print(
        f"Completed: {game_type} {parameter}, game {trial} | "
        f"contributions={contributions} | "
        f"Nash={outcome['is_nash']}",
        flush=True,
    )

    return outcome


def export_results(run_dir):
    """Export all completed games in this run to CSV."""
    paths = sorted(run_dir.glob("*/trial_*/outcome.json"))
    rows = []

    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))

        for field in (
            "contributions",
            "payoffs",
            "individual_regrets",
        ):
            row[field] = json.dumps(row[field])

        rows.append(row)

    if not rows:
        return

    output_path = run_dir / "games.csv"
    temporary = output_path.with_suffix(".tmp")

    with temporary.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(output_path)
    print(f"Completed games exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials",
        type=int,
        default=settings.NUM_TRIALS,
        help="Target games per condition, including saved games.",
    )
    args = parser.parse_args()

    if not 1 <= args.trials <= settings.NUM_TRIALS:
        parser.error(
            f"--trials must be between 1 and {settings.NUM_TRIALS}"
        )

    # Avoid hidden SDK retries during experimental collection.
    if settings.LLM_MAX_RETRIES != 0:
        parser.error(
            "Set LLM_MAX_RETRIES = 0 for explicit failure handling."
        )

    run_dir, conditions = prepare_run()

    print(f"Model: {get_model()}")
    print(f"Agents per game: {settings.NUM_AGENTS}")
    print(f"Conditions: {len(conditions)}")
    print(f"Target games per condition: {args.trials}")
    print(f"Results directory: {run_dir}")

    try:
        with create_client() as client:
            # Interleave conditions across trials.
            for trial in range(1, args.trials + 1):
                for game_type, parameter in conditions:
                    collect_game(
                        client,
                        run_dir,
                        game_type,
                        parameter,
                        trial,
                    )

    except KeyboardInterrupt:
        print("\nStopped. Saved decisions will be reused.")

    except Exception as exc:
        print(
            f"\nStopped after {type(exc).__name__}. "
            "Saved decisions are preserved."
        )
        raise

    finally:
        export_results(run_dir)


if __name__ == "__main__":
    main()