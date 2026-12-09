"""Tests for longitudinal SaaS cohort generation and DuckDB point-in-time feature mart."""

from __future__ import annotations

import numpy as np
import pandas as pd

from saas_churn_roi.config import FEATURE_COLUMNS
from saas_churn_roi.data_gen import generate_saas_cohort
from saas_churn_roi.features import build_feature_mart


def test_cohort_shape_segments_and_determinism(raw_df: pd.DataFrame) -> None:
    assert raw_df["account_id"].nunique() == 1200
    assert raw_df["month_idx"].nunique() == 18
    assert 15_000 <= len(raw_df) <= 21_000

    seg_means = raw_df.groupby("segment")["arr_usd"].mean()
    assert set(seg_means.index) == {"SMB", "Mid-Market", "Enterprise"}
    assert seg_means["SMB"] < seg_means["Mid-Market"] < seg_means["Enterprise"]

    # Determinism check
    raw_df_2 = generate_saas_cohort(n_accounts=1200, n_months=18, seed=42)
    pd.testing.assert_frame_equal(raw_df, raw_df_2)


def test_churned_accounts_do_not_reappear_in_future_months(raw_df: pd.DataFrame) -> None:
    churn_events = raw_df[raw_df["churn_next_30d"] == 1][["account_id", "month_idx"]]
    assert len(churn_events) > 250

    max_month_by_account = raw_df.groupby("account_id")["month_idx"].max()
    merged = churn_events.merge(
        max_month_by_account.rename("max_observed_month"),
        on="account_id",
        how="left",
    )
    assert (merged["month_idx"] == merged["max_observed_month"]).all()


def test_duckdb_feature_mart_columns_and_finite_values(feature_df: pd.DataFrame) -> None:
    for col in FEATURE_COLUMNS:
        assert col in feature_df.columns
        vals = feature_df[col].to_numpy(dtype=float)
        assert np.isfinite(vals).all(), f"Non-finite values in feature column {col}"
    assert int(feature_df["month_idx"].min()) == 3


def test_zero_future_leakage_strict_perturbation(raw_df: pd.DataFrame) -> None:
    """Perturbing all snapshots strictly after cutoff T must not change any feature row <= T."""
    cutoff_month = 10
    baseline_mart = build_feature_mart(raw_df)
    baseline_past = (
        baseline_mart[baseline_mart["month_idx"] <= cutoff_month]
        .sort_values(["month_idx", "account_id"])
        .reset_index(drop=True)
    )

    corrupted_raw = raw_df.copy()
    future_mask = corrupted_raw["month_idx"] > cutoff_month
    corrupted_raw.loc[future_mask, "weekly_active_sessions"] *= 75.0
    corrupted_raw.loc[future_mask, "active_seats"] = 1
    corrupted_raw.loc[future_mask, "support_tickets_30d"] = 999
    corrupted_raw.loc[future_mask, "sla_breaches_30d"] = 250
    corrupted_raw.loc[future_mask, "billing_failures_30d"] = 99
    corrupted_raw.loc[future_mask, "exec_sponsor_changed"] = 1
    corrupted_raw.loc[future_mask, "nps_score"] = -100
    corrupted_raw.loc[future_mask, "arr_usd"] = 1.0
    corrupted_raw.loc[future_mask, "churn_next_30d"] = 1.0

    corrupted_mart = build_feature_mart(corrupted_raw)
    corrupted_past = (
        corrupted_mart[corrupted_mart["month_idx"] <= cutoff_month]
        .sort_values(["month_idx", "account_id"])
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        baseline_past[FEATURE_COLUMNS],
        corrupted_past[FEATURE_COLUMNS],
        check_exact=True,
    )


def test_duckdb_rolling_windows_match_manual_calculation(
    raw_df: pd.DataFrame, feature_df: pd.DataFrame
) -> None:
    # Pick an account active through at least month 6
    counts = raw_df.groupby("account_id")["month_idx"].nunique()
    acc_id = str(counts[counts >= 10].index[0])

    raw_acc = raw_df[raw_df["account_id"] == acc_id].sort_values("month_idx").reset_index(drop=True)
    feat_acc = feature_df[feature_df["account_id"] == acc_id].sort_values("month_idx").reset_index(drop=True)

    # Verify month_idx == 6 against raw history strictly at months 3..6
    target_m = int(feat_acc["month_idx"].iloc[3])
    feat_row = feat_acc[feat_acc["month_idx"] == target_m].iloc[0]

    r_now = raw_acc[raw_acc["month_idx"] == target_m].iloc[0]
    r_m2 = raw_acc[raw_acc["month_idx"] == target_m - 2].iloc[0]
    win_90d = raw_acc[(raw_acc["month_idx"] >= target_m - 2) & (raw_acc["month_idx"] <= target_m)]
    prior_3m = raw_acc[(raw_acc["month_idx"] >= target_m - 3) & (raw_acc["month_idx"] <= target_m - 1)]

    expected_usage_delta_60d = np.clip(
        (r_now["weekly_active_sessions"] - r_m2["weekly_active_sessions"])
        / r_m2["weekly_active_sessions"],
        -0.95,
        3.0,
    )
    expected_billing_90d = float(win_90d["billing_failures_30d"].sum())
    expected_sla_90d = float(win_90d["sla_breaches_30d"].sum())
    expected_velocity = np.clip(
        r_now["support_tickets_30d"] / max(float(prior_3m["support_tickets_30d"].mean()), 0.5),
        0.0,
        10.0,
    )

    assert np.isclose(feat_row["usage_delta_60d"], expected_usage_delta_60d, atol=1e-6)
    assert np.isclose(feat_row["billing_failures_90d"], expected_billing_90d, atol=1e-6)
    assert np.isclose(feat_row["sla_breaches_90d"], expected_sla_90d, atol=1e-6)
    assert np.isclose(feat_row["ticket_spike_velocity"], expected_velocity, atol=1e-6)
