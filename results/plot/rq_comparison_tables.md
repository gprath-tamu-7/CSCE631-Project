# CSCE 631 results by research question

3,600 one-shot games across 72 experimental conditions. Each cell contains 50 games.

## RQ1. MPCR response

Mean contribution in tokens per agent, with a 95% percentile bootstrap interval across games.

| Model | Prompt | 4 agents · 0.30 | 4 agents · 0.50 | 4 agents · 0.75 | 10 agents · 0.30 | 10 agents · 0.50 | 10 agents · 0.75 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Claude Sonnet 4.5 | Objective | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Claude Sonnet 4.5 | Neutral | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 3.45 [2.25, 4.65] | 0.00 [0.00, 0.00] | 1.66 [0.96, 2.44] | 0.00 [0.00, 0.00] |
| GPT-5.2 | Objective | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| GPT-5.2 | Neutral | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.12 [0.00, 0.36] |
| Gemini 2.5 Pro | Objective | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Gemini 2.5 Pro | Neutral | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

## RQ2. Model and prompt framing

Funding counts, with (mean contribution per agent in tokens; percentage of agents contributing zero).

| Model | Mechanism | 4 · Objective | 4 · Neutral | 10 · Objective | 10 · Neutral |
| --- | --- | --- | --- | --- | --- |
| Claude Sonnet 4.5 | Retained | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) |
| Claude Sonnet 4.5 | Refund | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) |
| Claude Sonnet 4.5 | Refund + rebate | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) | 35/50 (9.72; 19.0%) | 50/50 (12.00; 0.0%) |
| GPT-5.2 | Retained | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) | 0/50 (0.00; 100.0%) | 49/50 (11.88; 1.0%) |
| GPT-5.2 | Refund | 23/50 (8.72; 54.0%) | 50/50 (12.00; 0.0%) | 0/50 (0.00; 100.0%) | 29/50 (9.05; 24.6%) |
| GPT-5.2 | Refund + rebate | 0/50 (0.00; 100.0%) | 50/50 (12.00; 0.0%) | 0/50 (0.00; 100.0%) | 50/50 (13.49; 0.0%) |
| Gemini 2.5 Pro | Retained | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) | 50/50 (12.62; 0.0%) | 50/50 (12.00; 0.0%) |
| Gemini 2.5 Pro | Refund | 50/50 (12.00; 0.0%) | 50/50 (12.00; 0.0%) | 50/50 (12.97; 0.0%) | 50/50 (12.14; 0.0%) |
| Gemini 2.5 Pro | Refund + rebate | 50/50 (13.54; 0.0%) | 50/50 (12.53; 0.0%) | 36/50 (9.92; 18.2%) | 50/50 (12.64; 0.0%) |

## RQ3. Funding and welfare

Each mechanism and size pools 50 games from each of six model–prompt cells. Welfare is in tokens per agent, with a 95% bootstrap interval stratified by model and prompt. Successful provision paid 24 tokens per agent with four agents and 60 with ten.

| Mechanism | 4 · Funded | 4 · Welfare | 10 · Funded | 10 · Welfare |
| --- | --- | --- | --- | --- |
| Retained | 300/300 (100.0%) | 32.00 [32.00, 32.00] | 249/300 (83.0%) | 59.72 [59.33, 59.93] |
| Refund | 273/300 (91.0%) | 30.49 [30.33, 30.65] | 229/300 (76.3%) | 56.45 [55.43, 57.56] |
| Refund + rebate | 250/300 (83.3%) | 30.00 [30.00, 30.00] | 221/300 (73.7%) | 55.36 [53.92, 56.80] |

## RQ4. Nash equilibrium and deviation regret

Mean maximum regret is the average of each game's largest unilateral payoff gain, in tokens.

| Mechanism | 4 · Nash | 4 · Regret | 10 · Nash | 10 · Regret |
| --- | --- | --- | --- | --- |
| Retained | 300/300 (100.0%) | 0.00 | 281/300 (93.7%) | 0.79 |
| Refund | 276/300 (92.0%) | 1.35 | 269/300 (89.7%) | 1.16 |
| Refund + rebate | 244/300 (81.3%) | 1.04 | 262/300 (87.3%) | 1.84 |

### Worked example with GPT-5.2 under refund plus rebate

| Agents | Prompt | Funded | Nash | Mean maximum regret |
| --- | --- | --- | --- | --- |
| 4 | Objective | 0/50 | 50/50 | 0.00 |
| 4 | Neutral | 50/50 | 50/50 | 0.00 |
| 10 | Objective | 0/50 | 50/50 | 0.00 |
| 10 | Neutral | 50/50 | 36/50 | 3.93 |

Intervals describe sampling variation under an independent-game approximation within each cell. Identical observed outcomes can yield a zero-width bootstrap interval. The CSV includes 95% Wilson intervals for per-cell binary rates. All uncertainty calculations use games as the unit.
