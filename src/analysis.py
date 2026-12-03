import argparse
import csv
from pathlib import Path

from scipy.stats import fisher_exact

from plot_graphs import MECHANISMS, MODELS, PROMPTS, SIZES, read_games


def compare(counts, size, model, baseline_prompt, baseline_rule,
            comparison_prompt, comparison_rule):
    baseline_funded, baseline_games = counts[size, model, baseline_prompt, baseline_rule]
    comparison_funded, comparison_games = counts[size, model, comparison_prompt, comparison_rule]
    table = [
        [baseline_funded, baseline_games - baseline_funded],
        [comparison_funded, comparison_games - comparison_funded],
    ]
    return {
        "agents": size,
        "model": model,
        "baseline_prompt": baseline_prompt,
        "baseline_mechanism": baseline_rule,
        "baseline_funded": baseline_funded,
        "baseline_games": baseline_games,
        "comparison_prompt": comparison_prompt,
        "comparison_mechanism": comparison_rule,
        "comparison_funded": comparison_funded,
        "comparison_games": comparison_games,
        "funding_change_pp": 100 * (
            comparison_funded / comparison_games - baseline_funded / baseline_games
        ),
        "p_fisher": fisher_exact(table, alternative="two-sided").pvalue,
    }


def adjust_holm(rows):
    """Adjust the p-values within one family, preserving the input row order."""
    running_max = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda row: row["p_fisher"])):
        scaled = min(1.0, (len(rows) - rank) * row["p_fisher"])
        running_max = max(running_max, scaled)
        row["p_holm"] = running_max
        row["significant_at_0_05"] = running_max <= 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--out", type=Path, default=Path("results/plot/funding_fisher_holm.csv")
    )
    args = parser.parse_args()

    cells = read_games(args.data_dir)
    counts = {
        key: (sum(game["funded"] for game in games), len(games))
        for key, games in cells.items()
        if key[-1] in MECHANISMS
    }
    prompt_rows = [
        {"family": "prompt", **compare(counts, size, model, "objective", rule, "neutral", rule)}
        for size in SIZES
        for model in MODELS
        for rule in MECHANISMS
    ]
    mechanism_rows = [
        {"family": "mechanism", **compare(counts, size, model, prompt, "retained", prompt, rule)}
        for size in SIZES
        for model in MODELS
        for prompt in PROMPTS
        for rule in ("refund", "refund_rebate")
    ]
    for rows in (prompt_rows, mechanism_rows):
        adjust_holm(rows)
        count = sum(row["significant_at_0_05"] for row in rows)
        print(f'{rows[0]["family"]}: {count}/{len(rows)} significant after Holm correction')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prompt_rows[0]))
        writer.writeheader()
        writer.writerows(prompt_rows + mechanism_rows)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
