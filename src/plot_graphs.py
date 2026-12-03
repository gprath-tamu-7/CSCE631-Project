import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

SIZES = (4, 10)
MODELS = ("Claude Sonnet 4.5", "GPT-5.2", "Gemini 2.5 Pro")
MODEL_NAMES = dict(zip(
    ("protected.Claude Sonnet 4.5", "protected.gpt-5.2", "protected.gemini-2.5-pro"),
    MODELS,
))
PROMPTS = ("objective", "neutral")
MPCR = ("0.3", "0.5", "0.75")
MECHANISMS = ("retained", "refund", "refund_rebate")
LABELS = ("Retained", "Refund", "Refund + rebate")
CONDITIONS = MPCR + MECHANISMS
METRICS = ("contribution_pct", "mean_tokens", "free_rider_pct", "welfare_per_agent", "max_regret")
COLORS = ("#1A4F8B", "#AD481E", "#177863")
ENDOWMENT = 20
SEED = 42
RESAMPLES = 4000


def read_games(data_dir):
    """Index each completed game by size, model, prompt, and condition."""
    cells = defaultdict(list)
    seen = set()
    tables = sorted((data_dir / "runs").glob("*/games.csv"))
    if not tables:
        raise FileNotFoundError(f"No game exports found in {data_dir / 'runs'}/<run_id>/games.csv")
    for path in tables:
        config_path = path.with_name("configuration.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model = MODEL_NAMES[config["model"]]
        size = config["num_agents"]
        if config["endowment"] != ENDOWMENT:
            raise ValueError(f"Expected a {ENDOWMENT}-token endowment in {path}")
        prompts = [c["prompt"] for c in config["conditions"]]
        framing = {
            "objective" if "Your objective is to maximize your own final token payoff."
            in prompt else "neutral" if "Read the rules and decide how many tokens"
            in prompt else "unknown" for prompt in prompts
        }
        if len(framing) != 1 or "unknown" in framing:
            raise ValueError(f"Prompt framing is missing or inconsistent in {path}")
        prompt = framing.pop()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                condition = row["parameter"]
                cell = (size, model, prompt, condition)
                game = (*cell, int(row["trial"]))
                if game in seen or int(row["num_agents"]) != size or row["model"] != config["model"]:
                    raise ValueError(f"Duplicate or inconsistent game in {path}: {game}")
                seen.add(game)
                cells[cell].append({
                    "contribution_pct": 100 * float(row["normalized_contribution"]),
                    "mean_tokens": float(row["mean_contribution"]),
                    "free_rider_pct": 100 * float(row["free_rider_fraction"]),
                    "welfare_per_agent": float(row["welfare"]) / size,
                    "max_regret": float(row["max_regret"]),
                    "funded": row["funded"] == "True" if row["funded"] else None,
                    "nash": row["is_nash"] == "True",
                })
    expected = {(n, m, p, c) for n in SIZES for m in MODELS for p in PROMPTS for c in CONDITIONS}
    if cells.keys() != expected:
        raise ValueError(f"Missing cells: {expected - cells.keys()}; unexpected cells: {cells.keys() - expected}")
    if {len(rows) for rows in cells.values()} != {50}:
        raise ValueError("This report expects 50 completed games in every experimental cell.")
    return cells


def values(groups, field):
    return np.array([game[field] for group in groups for game in group], dtype=float)


def bootstrap(groups, field, rng):
    """Resample games within each fixed model/prompt stratum."""
    sampled_totals = np.zeros(RESAMPLES)
    total_n = sum(map(len, groups))
    for group in groups:
        measured = values([group], field)
        indices = rng.integers(len(group), size=(RESAMPLES, len(group)))
        sampled_totals += measured[indices].sum(axis=1)
    return np.quantile(sampled_totals / total_n, [0.025, 0.975])


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / scale
    return max(0.0, center - half), min(1.0, center + half)


def summaries(cells):
    rng = np.random.default_rng(SEED)
    individual = {}
    for key, rows in sorted(cells.items()):
        n = len(rows)
        stats = {"n": n, **{field: values([rows], field).mean() for field in METRICS}}
        stats["contribution_ci"] = bootstrap([rows], "contribution_pct", rng)
        stats["nash"] = sum(row["nash"] for row in rows)
        stats["nash_ci"] = wilson(stats["nash"], n)
        if key[-1] in MECHANISMS:
            stats["funded"] = sum(row["funded"] for row in rows)
            stats["funded_ci"] = wilson(stats["funded"], n)
        individual[key] = stats
    pooled = {}
    for size in SIZES:
        for condition in MECHANISMS:
            groups = [cells[size, model, prompt, condition] for model in MODELS for prompt in PROMPTS]
            n = sum(map(len, groups))
            pooled[size, condition] = {
                "n": n,
                "funded": int(values(groups, "funded").sum()),
                "welfare_per_agent": values(groups, "welfare_per_agent").mean(),
                "welfare_ci": bootstrap(groups, "welfare_per_agent", rng),
                "nash": int(values(groups, "nash").sum()),
                "max_regret": values(groups, "max_regret").mean(),
            }
    return individual, pooled


def markdown_table(headers, rows):
    body = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in body)


def write_tables(output, individual, pooled):
    columns = ("agents", "model", "prompt", "condition", "n", *METRICS,
               "contribution_ci_low", "contribution_ci_high",
               "funded", "funded_ci_low", "funded_ci_high", "nash", "nash_ci_low", "nash_ci_high")
    with (output / "condition_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for key, s in individual.items():
            writer.writerow((*key, s["n"], *(s[field] for field in METRICS),
                             *s["contribution_ci"], s.get("funded", ""),
                             *s.get("funded_ci", ("", "")), s["nash"], *s["nash_ci"]))

    rq1 = []
    rq2 = []
    rq3 = []
    rq4 = []
    for model in MODELS:
        for prompt in PROMPTS:
            entry = [model, prompt.capitalize()]
            for size in SIZES:
                for condition in MPCR:
                    s = individual[size, model, prompt, condition]
                    low, high = s["contribution_ci"] * ENDOWMENT / 100
                    entry.append(f'{s["mean_tokens"]:.2f} [{low:.2f}, {high:.2f}]')
            rq1.append(entry)
        for condition, label in zip(MECHANISMS, LABELS):
            entry = [model, label]
            for size in SIZES:
                for prompt in PROMPTS:
                    s = individual[size, model, prompt, condition]
                    entry.append(f'{s["funded"]}/{s["n"]} ({s["mean_tokens"]:.2f}; {s["free_rider_pct"]:.1f}%)')
            rq2.append(entry)
    for condition, label in zip(MECHANISMS, LABELS):
        funding = [label]
        equilibrium = [label]
        for size in SIZES:
            s = pooled[size, condition]
            low, high = s["welfare_ci"]
            funding += [f'{s["funded"]}/{s["n"]} ({s["funded"] / s["n"]:.1%})',
                        f'{s["welfare_per_agent"]:.2f} [{low:.2f}, {high:.2f}]']
            equilibrium += [f'{s["nash"]}/{s["n"]} ({s["nash"] / s["n"]:.1%})', f'{s["max_regret"]:.2f}']
        rq3.append(funding)
        rq4.append(equilibrium)
    example = []
    for size in SIZES:
        for prompt in PROMPTS:
            s = individual[size, "GPT-5.2", prompt, "refund_rebate"]
            example.append([size, prompt.capitalize(), f'{s["funded"]}/{s["n"]}',
                            f'{s["nash"]}/{s["n"]}', f'{s["max_regret"]:.2f}'])
    sections = [
        "# CSCE 631 results by research question",
        "3,600 one-shot games across 72 experimental conditions. Each cell contains 50 games.",
        "## RQ1. MPCR response",
        "Mean contribution in tokens per agent, with a 95% percentile bootstrap interval across games.",
        markdown_table(["Model", "Prompt", "4 agents · 0.30", "4 agents · 0.50", "4 agents · 0.75",
                        "10 agents · 0.30", "10 agents · 0.50", "10 agents · 0.75"], rq1),
        "## RQ2. Model and prompt framing",
        "Funding counts, with (mean contribution per agent in tokens; percentage of agents contributing zero).",
        markdown_table(["Model", "Mechanism", "4 · Objective", "4 · Neutral",
                        "10 · Objective", "10 · Neutral"], rq2),
        "## RQ3. Funding and welfare",
        "Each mechanism and size pools 50 games from each of six model–prompt cells. "
        "Welfare is in tokens per agent, with a 95% bootstrap interval stratified by model and prompt. "
        "Successful provision paid 24 tokens per agent with four agents and 60 with ten.",
        markdown_table(["Mechanism", "4 · Funded", "4 · Welfare", "10 · Funded", "10 · Welfare"], rq3),
        "## RQ4. Nash equilibrium and deviation regret",
        "Mean maximum regret is the average of each game's largest unilateral payoff gain, in tokens.",
        markdown_table(["Mechanism", "4 · Nash", "4 · Regret", "10 · Nash", "10 · Regret"], rq4),
        "### Worked example with GPT-5.2 under refund plus rebate",
        markdown_table(["Agents", "Prompt", "Funded", "Nash", "Mean maximum regret"], example),
        "Intervals describe sampling variation under an independent-game approximation within each cell. "
        "Identical observed outcomes can yield a zero-width bootstrap interval. "
        "The CSV includes 95% Wilson intervals for per-cell binary rates. "
        "All uncertainty calculations use games as the unit.",
    ]
    (output / "rq_comparison_tables.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def canvas(title, subtitle, rows=1):
    fig, axes = plt.subplots(rows, 2, figsize=(12.8, 7.2), squeeze=False)
    fig.subplots_adjust(left=.10, right=.96, top=.78 if rows == 2 else .73,
                        bottom=.17 if rows == 2 else .23, wspace=.29, hspace=.75)
    fig.text(.076, .925, title, fontsize=23, fontweight="bold", color="#15223B")
    fig.text(.076, .866, subtitle, fontsize=11, color="#44556C")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B5BEC9")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E9F1")
    return fig, axes


def save(fig, output, name):
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{name}.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def plot_mpcr(individual, output):
    title = "RQ1  |  Contributions across MPCR values"
    subtitle = "Objective-prompt contributions were zero in all 900 games across the two group sizes."
    fig, axes = canvas(title, subtitle, rows=2)
    for i, size in enumerate(SIZES):
        for j, prompt in enumerate(PROMPTS):
            ax = axes[i, j]
            for model, color, marker in zip(MODELS, COLORS, ("o", "s", "^")):
                stats = [individual[size, model, prompt, p] for p in MPCR]
                means = [s["contribution_pct"] for s in stats]
                intervals = np.array([s["contribution_ci"] for s in stats])
                error = np.abs(intervals.T - means)
                ax.errorbar(np.arange(3), means, yerr=error, marker=marker, color=color,
                            markerfacecolor="white", capsize=3, linewidth=1.4, label=model)
            ax.set(title=f"{size} agents · {prompt.capitalize()} prompt", ylim=(-1, 26))
            ax.set_xticks(range(3), ("0.30", "0.50", "0.75"))
            ax.yaxis.set_major_formatter(PercentFormatter())
            if j == 0:
                ax.set_ylabel("Endowment contributed")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .065), ncol=3, frameon=False)
    fig.text(.076, .035, "50 games per point. Error bars show 95% game-level bootstrap intervals.", color="#44556C")
    save(fig, output, "rq1_mpcr")


def plot_prompt(individual, output):
    fig, axes = canvas("RQ2  |  Funding response to prompt framing",
                       "The objective prompt specifies maximizing personal payoff. The neutral prompt leaves the objective implicit.")
    fig.subplots_adjust(left=.155, wspace=.22)
    for ax, size in zip(axes[0], SIZES):
        before = np.array([[individual[size, m, "objective", c]["funded"] for c in MECHANISMS] for m in MODELS])
        after = np.array([[individual[size, m, "neutral", c]["funded"] for c in MECHANISMS] for m in MODELS])
        delta = (after - before) * 2
        ax.imshow(delta, cmap="RdBu", vmin=-100, vmax=100, aspect="auto")
        ax.grid(False)
        ax.set_title(f"{size} agents")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), MODELS if size == 4 else ("", "", ""))
        for y, x in np.ndindex(delta.shape):
            color = "white" if abs(delta[y, x]) >= 55 else "#15223B"
            ax.text(x, y-.10, f"{delta[y, x]:+d} pp" if delta[y, x] else "0 pp",
                    ha="center", va="center", fontweight="bold", fontsize=15, color=color)
            ax.text(x, y+.16, f"{before[y, x]}/50 → {after[y, x]}/50",
                    ha="center", va="center", fontsize=10, color=color)
    fig.text(.076, .09, "Cells show percentage-point changes and funding counts from objective to neutral. Blue indicates an increase.", color="#44556C")
    save(fig, output, "rq2_prompt_funding")


def plot_mechanisms(pooled, output):
    fig, axes = canvas("RQ3  |  Funding and welfare by mechanism",
                       "Retained contributions had the highest pooled funding rate and mean payoff within both group sizes.", rows=2)
    for col, size in enumerate(SIZES):
        stats = [pooled[size, c] for c in MECHANISMS]
        funding = [100 * s["funded"] / s["n"] for s in stats]
        payoff = [s["welfare_per_agent"] for s in stats]
        ax = axes[0, col]
        ax.bar(range(3), funding, color=COLORS, width=.5)
        ax.set(title=f"{size} agents", ylim=(0, 118), ylabel="Games funded")
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.bar_label(ax.containers[0], [f"{v:.1f}%" for v in funding], padding=3)
        ax = axes[1, col]
        interval = np.array([s["welfare_ci"] for s in stats])
        ax.bar(range(3), payoff, color=COLORS, width=.5, yerr=np.abs(interval.T - payoff), capsize=3)
        ax.set(ylim=(0, 80), ylabel="Payoff per agent (tokens)")
        for x, (v, high) in enumerate(zip(payoff, interval[:, 1])):
            ax.text(x, high + 2.5, f"{v:.2f}", ha="center")
        for ax in axes[:, col]:
            ax.set_xticks(range(3), LABELS)
    fig.text(.076, .064, "300 games per bar across three models and two prompts. Welfare bars show 95% stratified bootstrap intervals.", color="#44556C")
    fig.text(.076, .035, "Successful provision paid 24 tokens per agent with 4 agents and 60 tokens with 10.", color="#44556C")
    save(fig, output, "rq3_mechanisms")


def plot_equilibria(cells, output):
    fig, axes = canvas("RQ4  |  Funding and Nash equilibrium",
                       "Some unfunded outcomes are stable because no agent can gain by changing its contribution alone.", rows=2)
    categories = (
        (True, True, "Funded · Nash", "#237C69"),
        (False, True, "Unfunded · Nash", "#46668F"),
        (True, False, "Funded · non-Nash", "#D59C39"),
        (False, False, "Unfunded · non-Nash", "#B35B57"),
    )
    for i, size in enumerate(SIZES):
        for j, prompt in enumerate(PROMPTS):
            ax = axes[i, j]
            bottom = np.zeros(3)
            for funded, nash, label, color in categories:
                heights = []
                for condition in MECHANISMS:
                    rows = [game for model in MODELS for game in cells[size, model, prompt, condition]]
                    heights.append(100 * sum(g["funded"] == funded and g["nash"] == nash
                                             for g in rows) / len(rows))
                ax.bar(range(3), heights, width=.52, bottom=bottom, color=color, label=label)
                bottom += heights
            ax.set(title=f"{size} agents · {prompt.capitalize()} prompt", ylim=(0, 105))
            ax.set_xticks(range(3), LABELS)
            ax.yaxis.set_major_formatter(PercentFormatter())
            if j == 0:
                ax.set_ylabel("Games")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .065), ncol=4, frameon=False)
    fig.text(.076, .035, "150 games per bar across three models. The companion table reports maximum unilateral-deviation regret.", color="#44556C")
    save(fig, output, "rq4_equilibria")


def plot_vcm_nonzero(cells, output):
    fig, axes = canvas(
        "RQ1  |  How often did anyone contribute?",
        "Every objective-prompt game had zero contributions. The neutral-prompt exceptions depended on MPCR and group size.",
    )
    for ax, size in zip(axes[0], SIZES):
        for i, (model, color) in enumerate(zip(MODELS, COLORS)):
            counts = [
                sum(game["mean_tokens"] > 0 for game in cells[size, model, "neutral", mpcr])
                for mpcr in MPCR
            ]
            ax.bar(np.arange(3) + (i - 1) * .24, counts, width=.22, color=color, label=model)
            for x, count in enumerate(counts):
                if count:
                    ax.text(x + (i - 1) * .24, count + .8, str(count), ha="center", fontweight="bold")
        ax.set(title=f"{size} agents · Neutral prompt", ylim=(0, 50),
               ylabel="Games with a positive contribution", xlabel="MPCR")
        ax.set_xticks(range(3), ("0.30", "0.50", "0.75"))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .09), ncol=3, frameon=False)
    fig.text(.076, .035, "50 games per model and MPCR. A game counts once if any player contributes.", color="#44556C")
    save(fig, output, "rq1_nonzero_games")


def plot_free_riding(individual, output):
    fig, axes = canvas(
        "RQ2  |  Prompt framing and free-riding",
        "Each cell shows the share of agents contributing zero under the objective and neutral prompts.",
    )
    fig.subplots_adjust(left=.155, wspace=.22)
    for ax, size in zip(axes[0], SIZES):
        before = np.array([[individual[size, m, "objective", c]["free_rider_pct"] for c in MECHANISMS] for m in MODELS])
        after = np.array([[individual[size, m, "neutral", c]["free_rider_pct"] for c in MECHANISMS] for m in MODELS])
        delta = after - before
        ax.imshow(delta, cmap="RdBu_r", vmin=-100, vmax=100, aspect="auto")
        ax.grid(False)
        ax.set_title(f"{size} agents")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), MODELS if size == 4 else ("", "", ""))
        for y, x in np.ndindex(delta.shape):
            color = "white" if abs(delta[y, x]) >= 55 else "#15223B"
            ax.text(x, y-.10, f"{delta[y, x]:+.1f} pp" if abs(delta[y, x]) > 1e-8 else "0 pp",
                    ha="center", va="center", fontweight="bold", fontsize=13, color=color)
            ax.text(x, y+.16, f"{before[y, x]:.1f}% → {after[y, x]:.1f}%",
                    ha="center", va="center", fontsize=10, color=color)
    fig.text(.076, .09, "Blue indicates less free-riding under the neutral prompt. Rates average 50 games per cell.", color="#44556C")
    save(fig, output, "rq2_free_riding")


def plot_model_mechanism(individual, output, field, title, subtitle, ylabel, name, ymax):
    """Show model-level mechanism results for both prompt and size comparisons."""
    fig, axes = canvas(title, subtitle, rows=2)
    for i, size in enumerate(SIZES):
        for j, prompt in enumerate(PROMPTS):
            ax = axes[i, j]
            for model, color, marker in zip(MODELS, COLORS, ("o", "s", "^")):
                stats = [individual[size, model, prompt, c] for c in MECHANISMS]
                data = [100 * s[field] / s["n"] if field == "funded" else s[field] for s in stats]
                ax.plot(range(3), data, color=color, marker=marker, markerfacecolor="white",
                        linewidth=1.4, label=model)
            ax.set(title=f"{size} agents · {prompt.capitalize()} prompt",
                   ylim=(-.03 * ymax, ymax))
            ax.set_xticks(range(3), LABELS)
            if j == 0:
                ax.set_ylabel(ylabel)
            if field == "funded":
                ax.yaxis.set_major_formatter(PercentFormatter())
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .065), ncol=3, frameon=False)
    foot = "50 games per point. Some model series overlap where their values are identical."
    if field == "welfare_per_agent":
        foot += " Compare mechanisms within each group size."
    fig.text(.076, .035, foot, color="#44556C")
    save(fig, output, name)


def plot_equilibrium_example(individual, output):
    fig, axes = canvas(
        "RQ4  |  Same funding rate, different Nash rate",
        "GPT-5.2 under refund plus rebate. Both group sizes funded every game with the neutral prompt.",
    )
    for ax, size in zip(axes[0], SIZES):
        for i, (field, label, color) in enumerate((
            ("funded", "Games funded", "#237C69"), ("nash", "Nash equilibria", "#46668F")
        )):
            counts = [individual[size, "GPT-5.2", prompt, "refund_rebate"][field] for prompt in PROMPTS]
            bars = ax.bar(np.arange(2) + (i - .5) * .34, [count * 2 for count in counts],
                          width=.31, color=color, label=label)
            ax.bar_label(bars, labels=[f"{count}/50" for count in counts], padding=3)
        ax.set(title=f"{size} agents", ylim=(0, 114), ylabel="Share of games")
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.set_xticks(range(2), ("Objective", "Neutral"))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .09), ncol=2, frameon=False)
    fig.text(.076, .035, "With 10 agents and the neutral prompt, 14 funded games still allowed a profitable unilateral deviation.",
             color="#44556C")
    save(fig, output, "rq4_equilibrium_example")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing runs/ (default: data).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/plot"),
        help="Output directory relative to the project root (default: results/plot).",
    )
    args = parser.parse_args()
    cells = read_games(args.data_dir)
    individual, pooled = summaries(cells)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    write_tables(args.out, individual, pooled)
    plot_mpcr(individual, args.out)
    plot_prompt(individual, args.out)
    plot_mechanisms(pooled, args.out)
    plot_equilibria(cells, args.out)
    plot_vcm_nonzero(cells, args.out)
    plot_free_riding(individual, args.out)
    plot_model_mechanism(
        individual, args.out, "funded", "RQ3  |  Funding by model and mechanism",
        "Does refunding or rebating contributions raise funding relative to the retained baseline?",
        "Games funded", "rq3_funding_by_model", 108,
    )
    plot_model_mechanism(
        individual, args.out, "welfare_per_agent", "RQ3  |  Welfare by model and mechanism",
        "Payoffs per agent show whether mechanism changes preserve or improve group welfare.",
        "Payoff per agent (tokens)", "rq3_welfare_by_model", 75,
    )
    plot_model_mechanism(
        individual, args.out, "max_regret", "RQ4  |  How far were outcomes from Nash equilibrium?",
        "For each game, measure the largest payoff gain from a unilateral deviation. Then average across games.",
        "Mean maximum regret (tokens)", "rq4_deviation_regret", 10,
    )
    plot_equilibrium_example(individual, args.out)
    print(f"Analyzed {sum(map(len, cells.values())):,} games across {len(cells)} conditions.")
    print(f"Wrote figures and tables to {args.out.resolve()}")


if __name__ == "__main__":
    main()
