# Do LLM Contributors Respond to Incentives Like People Do?

**The MPCR Curve and the Provision-Point Fix for Public Goods**  
CSCE 631-D: Intelligent Agents · Texas A&M University · Fall 2026  
Gagan Kumar Chowdary Prathapaneni

This project studies how large language model agents contribute to a public good, how funding rules affect collective outcomes, and whether observed contributions form a pure-strategy Nash equilibrium. It evaluates three models in **3,600 one-shot games** across **72 conditions**, with **50 games per condition**.

## Research questions

1. How do voluntary contributions vary with the marginal per capita return (MPCR) and between four- and ten-agent configurations? How do the patterns compare with the Nash prediction and published human findings?
2. How do model choice and prompt framing affect contributions, free-riding, and funding?
3. Do refunds or proportional rebates improve funding and welfare relative to retained contributions?
4. Which provision-point outcomes are pure-strategy Nash equilibria, and how much could a player gain from a unilateral deviation?

## Reproduce the report from saved runs

Run these commands from the repository root. The offline analysis uses the saved local data and requires no model gateway access.

**PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/plot_graphs.py
python src/analysis.py
```

The project environment recorded in the report uses Python 3.13.15. The offline scripts were also verified in a separate environment with Python 3.12.16, NumPy 2.3.5, and Matplotlib 3.10.8.

The scripts expect one `configuration.json` and one `games.csv` in each of 12 saved run folders under `data/runs/`. A run folder corresponds to one model, group size, and prompt. Keep the agent decision JSON files if you also want to inspect the original responses and justifications.

| Output in `results/plot/` | Contents |
| --- | --- |
| `condition_summary.csv` | The 72 condition summaries, including contribution, funding, welfare, Nash status, regret, and confidence intervals. |
| `rq_comparison_tables.md` | Tables organized by research question. |
| `funding_fisher_holm.csv` | All 42 funding comparisons, with denominators, percentage-point differences, raw Fisher p-values, and Holm-adjusted p-values. |
| `rq*.png` and `rq*.pdf` | Ten figures in both formats, including MPCR curves, prompt and mechanism comparisons, and equilibrium outcomes. |

Both scripts accept `--data-dir` if the saved runs are elsewhere. The path should point to the directory that contains `runs/`.

## Experimental design

Every game uses agents of the same model. Each agent starts with 20 tokens and chooses an integer contribution from 0 to 20. Agents receive identical rules within a condition and choose in fresh contexts without seeing other choices or receiving feedback. The model returns a contribution and a one-sentence justification. The objective prompt explicitly asks the player to maximize its own final token payoff. The neutral prompt asks for a contribution after presenting the same rules. The exact prompts are in the run manifests.

| Factor | Values |
| --- | --- |
| Model | Claude Sonnet 4.5, GPT-5.2, Gemini 2.5 Pro |
| Group size | 4 or 10 agents |
| Prompt | Objective or neutral |
| Game conditions | MPCR 0.30, 0.50, and 0.75, plus retained contributions, refund, and refund with proportional rebate |
| Games per condition | 50 |
| Sampling | Temperature 1, maximum 16,384 response tokens |
| Nash tolerance | 10⁻⁹ tokens |

### Voluntary contributions

Each player keeps its unspent endowment and receives MPCR × total group contributions. Since the MPCR is below one in every tested condition, giving zero is strictly dominant. Full contribution maximizes the sum of payoffs in each tested configuration because group size × MPCR exceeds one.

### Provision-point mechanisms

The project is funded when total contributions reach 60% of the group's endowment. The threshold is 48 tokens for four agents and 120 for ten. Successful provision gives every player 24 or 60 tokens, respectively, in addition to the player's unspent endowment and any refund or rebate.

| Rule | Below the threshold | At or above the threshold |
| --- | --- | --- |
| Retained contributions | Contributions are kept by the mechanism. | Contributions are kept by the mechanism. |
| Refund | Contributions are returned in full. | Contributions are kept by the mechanism. |
| Refund + proportional rebate | Contributions are returned in full. | Excess contributions above the threshold are rebated in proportion to each player's pledge. |

The equilibrium checker exhaustively evaluates all 21 unilateral contributions available to each agent. The largest payoff gain available to any player is the game's maximum deviation regret. A game is recorded as Nash when that gain is at most 10⁻⁹ tokens. Under the tested provision-point payoffs, exact-threshold profiles and the all-zero profile are Nash equilibria under all three rules. Under refund rules, some positive but unfunded profiles are also Nash when no single player can close the remaining funding gap.

## Collect new games through the gateway

Offline reproduction uses the saved runs. To collect new games, first obtain access to the Texas A&M model gateway. Create a local `.env` file at the repository root:

```dotenv
TAMU_BASE_URL=<gateway URL>
TAMU_API_KEY=<API key>
TAMU_CF_AUTH=<Cloudflare authorization>
TAMU_MODEL="protected.Claude Sonnet 4.5"
```

Keep the real `.env` file and its credentials out of Git. Existing terminal environment variables take precedence over entries in `.env`.

Use these exact values for `TAMU_MODEL`, one at a time:

- `protected.Claude Sonnet 4.5`
- `protected.gpt-5.2`
- `protected.gemini-2.5-pro`

For each model, edit `config/settings.py` and run all four combinations of `NUM_AGENTS` and `PROMPT_VARIANT`:

| Run for each model | `NUM_AGENTS` | `PROMPT_VARIANT` |
| --- | ---: | --- |
| 1 | 4 | `"objective"` |
| 2 | 4 | `"neutral"` |
| 3 | 10 | `"objective"` |
| 4 | 10 | `"neutral"` |

Keep the experiment defaults from the design table, `NUM_TRIALS = 50`, and `LLM_MAX_RETRIES = 0`. Compute the funding threshold from the group size, endowment, and threshold ratio as shown in the configuration. With the desired model, size, and prompt selected, run:

```powershell
python -m src.experiment_runner --trials 50
```

One invocation covers six conditions and collects up to 300 games. The runner derives the run directory from the model and configuration, validates responses, saves each successful decision, and logs errors. Rerunning the same command with the same configuration resumes the run and counts saved games toward the 50-game target. Use a separate working copy for a fresh replication so its data stay separate from the report's saved runs.

## Main findings

- **Voluntary contributions:** All players contributed zero in 1,761 of 1,800 VCM games, including all 900 objective-prompt games. The tested conditions showed no consistent increase in contributions as MPCR rose.
- **Funding:** Retained contributions funded 549/600 games (91.5%), refunds funded 502/600 (83.7%), and refunds plus rebates funded 471/600 (78.5%). Retained contributions also had the highest pooled mean payoff per agent within each group size.
- **Prompt and mechanism comparisons:** Seven of 18 prompt comparisons and five of 24 mechanism comparisons were significant at 0.05 after Holm correction within each family. All five significant mechanism comparisons had lower funding under the refund variant than under retention.
- **Equilibrium:** All 1,359 exact-threshold outcomes passed the Nash check, as did all 230 all-zero outcomes. No above-threshold outcome passed. In the four-agent GPT-5.2 refund-plus-rebate condition, the objective prompt produced 50 unfunded Nash outcomes, while the neutral prompt produced 50 funded Nash outcomes.

## Analysis and interpretation

Each game contributes one observation. The plotting script uses 4,000 game-level bootstrap resamples with seed 42 for contribution and welfare intervals and computes pointwise Wilson intervals for funding and Nash proportions. The funding test script uses two-sided Fisher exact tests. Prompt tests hold model, group size, and mechanism fixed. Mechanism tests hold model, group size, and prompt fixed and compare each refund variant with retention. Holm correction is applied separately to the 18 prompt comparisons and the 24 mechanism comparisons.

The tests and intervals use an independent-game approximation. The two prompt conditions each used one wording, and the provision benefit changed when group size changed. The published human benchmark used repeated decisions with feedback. These design differences limit the comparisons. Fresh gateway calls can produce different responses, and model versions may change over time.

## Project files

| Path | Role |
| --- | --- |
| `config/settings.py` | Game parameters, group size, prompt framing, and model sampling settings. |
| `src/experiment_runner.py` | Resumable collection and game export. |
| `src/llm_agent.py` | Prompt construction, gateway calls, and response validation. |
| `src/game_engine.py` | Voluntary-contribution and provision-point payoffs. |
| `src/equilibrium.py` | Unilateral-deviation and pure-strategy Nash checks. |
| `src/plot_graphs.py` | Condition summaries, confidence intervals, and figures. |
| `src/analysis.py` | Fisher tests and Holm correction. |
| `data/runs/` | Saved configurations, decisions, and game outcomes. |

## References

- Isaac and Walker (1988), *Group Size Effects in Public Goods Provision: The Voluntary Contributions Mechanism*. [DOI](https://doi.org/10.2307/1882648)
- Bagnoli and Lipman (1989), *Provision of Public Goods: Fully Implementing the Core through Private Contributions*. [DOI](https://doi.org/10.2307/2297502)
- Rondeau, Schulze, and Poe (1999), *Voluntary Revelation of the Demand for Public Goods Using a Provision Point Mechanism*. [DOI](https://doi.org/10.1016/S0047-2727(98)00104-2)
