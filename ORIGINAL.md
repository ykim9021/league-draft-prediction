# League of Legends draft predictor

How much can champion selection tell us before a professional match starts?
This Python project estimates Team 1's win probability from the two drafts.
The interactive tool also offers scouting notes and scenario charts. The evaluation below covers only the draft classifier.

## Historical evaluation

| Leaguepedia snapshot, May 1 – July 10, 2026 | Result |
| --- | ---: |
| Earlier games used for training | 2,369 |
| Later games held out | 593 |
| Logistic regression | 335/593 (56.5%) |
| Always choosing Team 1 | 314/593 (53.0%) |
| ROC AUC | 0.569 |

The model got 21 more games right than the fixed baseline on this split.
One time window provides limited evidence of performance across patches.
These results come from an offline run on cached match records. The snapshot is excluded from this repository. Live queries can return different data.

## From picks to probability

[Feature construction](lol_draft_predictor/model/features.py) compares the two teams on champion win rates by role, pick frequency, pair synergy, lane matchups and ban pressure. [Training](lol_draft_predictor/model/train.py) fits a regularized logistic regression on these five differences.

A champion winning twice in two appearances has a raw win rate of 100%. Adding five prior wins and five prior losses gives 7/12, or 58.3%. The adjustment matters less as the sample grows.

For a training game, the champion rate calculation first subtracts that appearance and its outcome. This prevents the target from contributing to its own win-rate estimate. Other training games may be later in time than that row. For the held-out games, the lookup tables stay fixed using only the earlier training period. After evaluation the deployment model is refitted on the full dataset.

## Run from the repository root

Use Python 3.11 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_features
python -m lol_draft_predictor.model.train
python -m lol_draft_predictor.cli
```

The tests run offline. Training and interactive scouting depend on the Leaguepedia Cargo API and its availability. Only load locally generated, trusted model files. The ignored cache directory holds generated models, query results and local game logs.

The classifier assumes role-ordered picks. Unusual role swaps, roster changes and patch shifts can weaken its estimates. In-game gold, creep score and solo kills are outside the five classifier inputs.

