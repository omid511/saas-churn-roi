"""Tests for leak-free temporal splits, expanding-window CV, calibration, and bootstrap CIs."""

from __future__ import annotations

import numpy as np

from saas_churn_roi.artifacts import PipelineBundle
from saas_churn_roi.config import TARGET_COL
from saas_churn_roi.modeling import TemporalSplits, bootstrap_metrics_ci


def test_temporal_splits_strict_monotonicity(splits: TemporalSplits) -> None:
    assert int(splits.train_df["month_idx"].max()) < int(splits.cal_df["month_idx"].min())
    assert int(splits.cal_df["month_idx"].max()) < int(splits.test_df["month_idx"].min())
    assert int(splits.test_df["month_idx"].max()) < int(splits.live_df["month_idx"].min())

    train_months = set(splits.train_df["month_idx"].unique())
    cal_months = set(splits.cal_df["month_idx"].unique())
    test_months = set(splits.test_df["month_idx"].unique())
    live_months = set(splits.live_df["month_idx"].unique())

    assert train_months.isdisjoint(cal_months)
    assert cal_months.isdisjoint(test_months)
    assert test_months.isdisjoint(live_months)

    assert splits.train_df[TARGET_COL].notna().all()
    assert splits.cal_df[TARGET_COL].notna().all()
    assert splits.test_df[TARGET_COL].notna().all()


def test_expanding_window_cv_strictly_forward(bundle: PipelineBundle) -> None:
    cv = bundle.eval_results["expanding_window_cv"]
    assert cv["n_folds"] >= 4
    prev_train_rows = 0
    for fold in cv["folds"]:
        assert fold["train_max_month"] < fold["val_month"]
        assert fold["train_rows"] > prev_train_rows
        prev_train_rows = fold["train_rows"]

    assert cv["summary"]["lightgbm"]["mean_roc_auc"] > cv["summary"]["heuristic"]["mean_roc_auc"]


def test_calibrated_lgbm_beats_heuristic_and_is_well_calibrated(bundle: PipelineBundle) -> None:
    models = bundle.eval_results["holdout_evaluation"]["models"]
    heur = models["heuristic"]["metrics"]
    lr = models["logistic_regression"]["metrics"]
    raw_lgbm = models["lightgbm_uncalibrated"]["metrics"]
    cal_lgbm = models["lightgbm_calibrated"]["metrics"]

    # Discrimination & ranking
    assert cal_lgbm["roc_auc"]["point"] > heur["roc_auc"]["point"]
    assert cal_lgbm["roc_auc"]["point"] > lr["roc_auc"]["point"]
    assert cal_lgbm["pr_auc"]["point"] > heur["pr_auc"]["point"]
    assert cal_lgbm["top_decile_lift"]["point"] >= 3.5

    # Calibration & proper scoring rule (Brier + ECE)
    assert cal_lgbm["brier_score"]["point"] < heur["brier_score"]["point"]
    assert cal_lgbm["ece"]["point"] < heur["ece"]["point"]
    assert cal_lgbm["ece"]["point"] <= raw_lgbm["ece"]["point"] + 0.005
    assert cal_lgbm["ece"]["point"] < 0.025


def test_bootstrap_confidence_intervals_contain_point_estimate() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.binomial(1, 0.12, size=600)
    y_prob = np.clip(0.05 + 0.45 * y_true + rng.normal(0, 0.12, size=600), 0.01, 0.99)

    ci_1 = bootstrap_metrics_ci(y_true, y_prob, n_bootstrap=150, seed=42)
    ci_2 = bootstrap_metrics_ci(y_true, y_prob, n_bootstrap=150, seed=42)
    assert ci_1 == ci_2

    for metric_name, vals in ci_1.items():
        assert vals["ci_low"] <= vals["point"] <= vals["ci_high"], f"CI violation on {metric_name}"
        assert vals["ci_high"] > vals["ci_low"], f"Degenerate CI on {metric_name}"
