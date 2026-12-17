# Can a draft predict the winner?

A Python study of professional League of Legends matches. The original model compares champion drafts. The new experiment asks how much predictive information comes from team strength and how quickly historical statistics become stale.

## Findings

We replayed 6,000 Leaguepedia games from February to July 2026 in timestamp order. Each row below covers a separate block of 1,200 matches. We refit the logistic regression on all earlier games at each block boundary.

| Earlier games | Original, fixed | Combined, fixed | Rolling Elo | Rolling draft | Rolling combined |
|---:|---:|---:|---:|---:|---:|
| 2,400 | 53.0% | 64.3% | 66.4% | 55.3% | 65.9% |
| 3,600 | 55.2% | 63.8% | 64.1% | 56.3% | 65.2% |
| 4,800 | 54.6% | 55.3% | 60.5% | 56.5% | 61.8% |

Across 3,600 forecasts the rolling combined model got 2,315 right (64.3%). Rolling Elo alone got 2,292 (63.7%). Most of the predictive signal came from team strength. The combined model lost to Elo on accuracy in the first block. See [all scores](results.txt) for ROC AUC, log loss and Brier score.

**Fixed** freezes history at the cutoff. **Rolling** keeps regression coefficients fixed but updates statistics after each timestamp. This assumes earlier results are known before the next timestamp, including within a series. Match completion times were unavailable. For a batch of future fixtures with no intervening results, use the fixed comparison.

### Stress check on the last 593 games

This window overlaps the last block and was inspected during development. It is exploratory. The [original short-history run](ORIGINAL.md) scored 56.5%. With 5,407 earlier games, the original scored 55.8%, the fixed combined model 54.8%, and the rolling combined model 59.2% (351 correct, AUC 0.632). Rolling draft alone had slightly better log loss (0.6797 vs 0.6809). Future patches and unseen teams need a fresh evaluation.

## How the forecast works

[History](forecast.py) builds five Team 1 minus Team 2 features before observing a result.

1. Elo gap in units of 100 points. All teams start equal. Each game adds 32 times the difference between outcome and expected probability to one team and subtracts it from the other.
2. Mean champion win rate by position.
3. Mean win rate across ten teammate pairs.
4. Mean win rate across five opposing lane pairs.
5. Team familiarity, the sum of log(1 + prior appearances) for each champion in its role on that team.

Features 2–4 add five virtual wins and five virtual losses per rate. All games at the same timestamp receive forecasts before any of their results enter history. The model assumes role-ordered picks and stable team names. It does not track individual roster changes. Elo across disconnected leagues may be poorly comparable.

## Run locally

Use Python 3.11+ and a virtual environment. The new offline entry point is forecast.py. The original interactive CLI is unchanged.

```sh
python -m pip install numpy pandas scikit-learn
python -m unittest -v test_features
python forecast.py history.json
python forecast.py history.json --teams T1 "G2 Esports" \
  --picks Jayce Vi Ahri Ashe Lulu Ornn Wukong Azir Jinx Thresh
```

Supply your own Leaguepedia ScoreboardGames JSON array. Each row needs GameId, DateTime_UTC, Team1, Team2, Winner (1 or 2), Team1Picks, Team2Picks, Team1Bans and Team2Bans. Picks and bans are comma-separated strings. List picks in top, jungle, mid, bot, support order. Use only games available before the proposed draft. Match team and champion spelling exactly. New teams start at zero. The example uses hypothetical picks and reports additive log-odds terms, not causal effects.

The benchmark expects enough history for both outcomes in every window. Cached data and model binaries are excluded. With the original project cache, use the 6,000-row JSON as history.json. Tested with numpy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0.

## Contributions

Alex Kim designed the original pipeline and project structure, then refined the implementation with Claude Code. OpenAI Codex implemented the rolling evaluation, Elo and familiarity features, offline forecast interface, tests and documentation.
