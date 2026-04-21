"""Time-series-aware data splitting with walk-forward cross-validation.

Implements the Stage 4 splitting strategy from the pipeline plan:
  - Walk-forward expanding-window CV (3+ folds)
  - 1-week embargo gap between train and test
  - 13-week final hold-out (never touched during CV or tuning)

Usage::

    from src.data.splitter import walk_forward_split, create_holdout_split, get_fold_data

    folds = walk_forward_split(ts_features, n_folds=3, test_weeks=13, embargo_weeks=1)
    holdout = create_holdout_split(ts_features, features, target, holdout_weeks=13)

    for fold in folds:
        data = get_fold_data(ts_features, fold, features, target)
        # data["X_train"], data["y_train"], data["X_test"], data["y_test"]
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def walk_forward_split(
    ts: pd.DataFrame,
    n_folds: int = 3,
    test_weeks: int = 13,
    embargo_weeks: int = 1,
    min_train_weeks: int = 52,
    holdout_weeks: int = 13,
) -> list[dict[str, Any]]:
    """Generate expanding-window walk-forward CV fold definitions.

    The most recent *holdout_weeks* are excluded from CV entirely (reserved
    for final unbiased evaluation).  Folds are generated working backwards
    from the holdout boundary.

    Parameters
    ----------
    ts : DataFrame
        Must contain a ``Week Start`` datetime column.
    n_folds : int
        Number of CV folds to create.
    test_weeks : int
        Number of weeks in each fold's test window.
    embargo_weeks : int
        Gap (in weeks) between train end and test start to prevent leakage.
    min_train_weeks : int
        Minimum required training weeks for a fold to be valid.
    holdout_weeks : int
        Weeks reserved as the final hold-out (excluded from CV).

    Returns
    -------
    list[dict]
        Each dict has keys: ``fold_idx``, ``train_start``, ``train_end``,
        ``test_start``, ``test_end``, ``train_weeks``, ``test_weeks``.
    """
    weeks = sorted(ts["Week Start"].unique())
    total_weeks = len(weeks)

    # Reserve the last holdout_weeks for final evaluation
    cv_end_idx = total_weeks - holdout_weeks - 1
    if cv_end_idx < 0:
        raise ValueError(
            f"Not enough data: {total_weeks} weeks available but "
            f"{holdout_weeks} needed for holdout."
        )

    folds: list[dict[str, Any]] = []

    for fold_num in range(n_folds, 0, -1):
        # How many folds back from the CV boundary are we?
        offset = (n_folds - fold_num) * test_weeks

        test_end_idx = cv_end_idx - offset
        test_start_idx = test_end_idx - test_weeks + 1
        train_end_idx = test_start_idx - embargo_weeks - 1
        train_start_idx = 0  # expanding window

        # Validate
        if test_start_idx < 0 or test_end_idx < 0 or train_end_idx < 0:
            continue
        if (train_end_idx - train_start_idx + 1) < min_train_weeks:
            continue

        folds.append(
            {
                "fold_idx": fold_num,
                "train_start": weeks[train_start_idx],
                "train_end": weeks[train_end_idx],
                "test_start": weeks[test_start_idx],
                "test_end": weeks[test_end_idx],
                "train_weeks": train_end_idx - train_start_idx + 1,
                "test_weeks": test_end_idx - test_start_idx + 1,
            }
        )

    folds.sort(key=lambda x: x["fold_idx"])
    return folds


def create_holdout_split(
    ts: pd.DataFrame,
    features: list[str],
    target: str,
    holdout_weeks: int = 13,
    embargo_weeks: int = 1,
) -> dict[str, Any]:
    """Create the final hold-out split with an embargo gap.

    The hold-out is the most recent *holdout_weeks* — never used during
    cross-validation, feature selection, or hyperparameter tuning.
    """
    max_date = ts["Week Start"].max()
    holdout_start = max_date - pd.Timedelta(weeks=holdout_weeks - 1)
    embargo_end = holdout_start - pd.Timedelta(weeks=embargo_weeks)

    train = ts[ts["Week Start"] <= embargo_end].copy()
    test = ts[ts["Week Start"] >= holdout_start].copy()

    return {
        "cutoff_date": embargo_end,
        "holdout_start": holdout_start,
        "embargo_weeks": embargo_weeks,
        "train": train,
        "test": test,
        "X_train": train[features],
        "y_train": train[target],
        "X_test": test[features],
        "y_test": test[target],
    }


def get_fold_data(
    ts: pd.DataFrame,
    fold: dict[str, Any],
    features: list[str],
    target: str,
) -> dict[str, Any]:
    """Extract train/test DataFrames for a specific CV fold."""
    train = ts[
        (ts["Week Start"] >= fold["train_start"])
        & (ts["Week Start"] <= fold["train_end"])
    ].copy()
    test = ts[
        (ts["Week Start"] >= fold["test_start"])
        & (ts["Week Start"] <= fold["test_end"])
    ].copy()

    return {
        "fold_idx": fold["fold_idx"],
        "train": train,
        "test": test,
        "X_train": train[features],
        "y_train": train[target],
        "X_test": test[features],
        "y_test": test[target],
    }


def print_split_summary(
    folds: list[dict[str, Any]],
    holdout: dict[str, Any] | None = None,
) -> None:
    """Pretty-print the walk-forward CV fold structure."""
    print("\n" + "=" * 70)
    print("WALK-FORWARD CROSS-VALIDATION FOLDS")
    print("=" * 70)
    for fold in folds:
        print(
            f"  Fold {fold['fold_idx']}: "
            f"Train [{fold['train_start'].strftime('%Y-%m-%d')} → "
            f"{fold['train_end'].strftime('%Y-%m-%d')}] "
            f"({fold['train_weeks']}w) │ "
            f"Test [{fold['test_start'].strftime('%Y-%m-%d')} → "
            f"{fold['test_end'].strftime('%Y-%m-%d')}] "
            f"({fold['test_weeks']}w)"
        )
    if holdout is not None:
        print(
            f"\n  Hold-out: "
            f"[{holdout['holdout_start'].strftime('%Y-%m-%d')} → "
            f"{holdout['test']['Week Start'].max().strftime('%Y-%m-%d')}] "
            f"({len(holdout['X_test'])} rows, "
            f"embargo={holdout['embargo_weeks']}w)"
        )
    print("=" * 70)
