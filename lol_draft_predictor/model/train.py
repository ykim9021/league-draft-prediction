"""
Train the draft win-probability model on real historical pro games pulled
from Leaguepedia (plus any user-logged real results, see
data_layer/game_log.py), and save the fitted model + lookup tables to disk.

Run directly (`python -m lol_draft_predictor.model.train`) to (re)build
the cached model bundle, e.g. after enough time has passed that you want
fresher data, or after logging new game results through the CLI.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from lol_draft_predictor.data_layer.data_pipeline import get_training_dataset, DEFAULT_META_SINCE
    from lol_draft_predictor.data_layer.game_log import load_logged_games_as_training_rows
    from lol_draft_predictor.model.features import (
        build_raw_stats, lookup_tables_from_raw,
        build_feature_matrix_loo, build_feature_matrix_plain, FEATURE_COLUMNS,
    )
else:
    from ..data_layer.data_pipeline import get_training_dataset, DEFAULT_META_SINCE
    from ..data_layer.game_log import load_logged_games_as_training_rows
    from .features import (
        build_raw_stats, lookup_tables_from_raw,
        build_feature_matrix_loo, build_feature_matrix_plain, FEATURE_COLUMNS,
    )

BUNDLE_PATH = Path(__file__).resolve().parent.parent / "cache" / "model_bundle.joblib"
MIN_GAMES_WARNING_THRESHOLD = 200


def train_and_save(since_date: str = DEFAULT_META_SINCE, limit: int = 8000, test_fraction: float = 0.2) -> dict:
    df = get_training_dataset(since_date=since_date, limit=limit)

    logged_df = load_logged_games_as_training_rows()
    if not logged_df.empty:
        df = pd.concat([df, logged_df], ignore_index=True) if not df.empty else logged_df

    if len(df) < 30:
        raise RuntimeError(
            f"Only found {len(df)} usable games since {since_date} -- too few to train on at all. "
            f"Widen since_date or increase limit in get_training_dataset()."
        )
    if len(df) < MIN_GAMES_WARNING_THRESHOLD:
        print(
            f"WARNING: only {len(df)} games since {since_date} -- lookup tables will be sparse and "
            f"the model's accuracy estimate will be noisy. This is a direct consequence of scoping "
            f"to the current meta only; widen since_date if you want a more stable (but staler) model."
        )

    df = df.sort_values("DateTime_UTC").reset_index(drop=True)

    # Time-based split: train on the older games, evaluate on the most recent
    # slice -- simulating the real use case of predicting an upcoming game
    # from past data.
    split_idx = int(len(df) * (1 - test_fraction))
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    # Honest evaluation: train-time features are leave-one-out within the
    # training corpus (a game never sees its own contribution to the stats
    # it's scored with); test-time features are computed from train-only
    # stats, so test games never influence the numbers used to score them,
    # even indirectly. See features.py's module docstring for why this
    # matters -- without it, accuracy numbers here would be badly inflated.
    raw_train = build_raw_stats(train_df)
    train_tables = lookup_tables_from_raw(raw_train)
    X_train, y_train = build_feature_matrix_loo(train_df, raw_train)
    X_test, y_test = build_feature_matrix_plain(test_df, train_tables)

    model = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
    with warnings.catch_warnings():
        # lbfgs takes some oversized steps early in optimization (and the
        # resulting coefficients can still overflow float64 during predict
        # on some rows) on these bounded [-1,1] features before the L2
        # penalty reins it back in -- benign, doesn't affect the converged
        # result, just noisy in a console.
        warnings.filterwarnings("ignore", message=".*matmul.*", category=RuntimeWarning)
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        try:
            test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        except ValueError:
            test_auc = float("nan")  # can happen if the test slice is single-class

    # The bundle actually shipped for predicting NEW (not-yet-played) games
    # uses the full corpus -- more data, and no leakage concern since a real
    # future draft was never part of any training row to begin with.
    raw_full = build_raw_stats(df)
    deploy_tables = lookup_tables_from_raw(raw_full)
    deploy_model = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
    X_full, y_full = build_feature_matrix_loo(df, raw_full)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*matmul.*", category=RuntimeWarning)
        deploy_model.fit(X_full, y_full)

    BUNDLE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": deploy_model,
            "tables": deploy_tables,
            "feature_columns": FEATURE_COLUMNS,
            "n_games": len(df),
            "n_logged_games": len(logged_df),
            "since_date": since_date,
            "train_acc": train_acc,
            "test_acc": test_acc,
            "test_auc": test_auc,
        },
        BUNDLE_PATH,
    )

    coefs = dict(zip(FEATURE_COLUMNS, model.coef_[0]))
    report = {
        "n_games": len(df),
        "n_logged_games": len(logged_df),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "train_acc": train_acc,
        "test_acc": test_acc,
        "test_auc": test_auc,
        "coefficients": coefs,
    }
    return report


if __name__ == "__main__":
    report = train_and_save()
    print(f"Trained on {report['n_games']} games ({report['n_train']} train / {report['n_test']} test), "
          f"including {report['n_logged_games']} from your logged results")
    print(f"Train accuracy: {report['train_acc']:.3f}")
    print(f"Test accuracy (time-holdout): {report['test_acc']:.3f}")
    print(f"Test AUC: {report['test_auc']:.3f}")
    print("Feature coefficients (positive = favors Team1 when higher):")
    for name, coef in report["coefficients"].items():
        print(f"  {name}: {coef:+.3f}")
