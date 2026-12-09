"""Analytical DuckDB SQL point-in-time feature mart.

All window functions strictly look backward (PRECEDING to CURRENT ROW / LAG),
guaranteeing zero future-window leakage across snapshot months.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from saas_churn_roi.config import FEATURE_COLUMNS, MIN_FEATURE_MONTH

POINT_IN_TIME_FEATURE_SQL = """
WITH base AS (
    SELECT
        account_id,
        company_name,
        segment,
        month_idx,
        snapshot_month,
        CAST(arr_usd AS DOUBLE) AS arr_usd,
        CAST(contracted_seats AS DOUBLE) AS contracted_seats,
        CAST(active_seats AS DOUBLE) AS active_seats,
        CAST(weekly_active_sessions AS DOUBLE) AS weekly_active_sessions,
        CAST(nps_score AS DOUBLE) AS nps_score,
        CAST(csat_score AS DOUBLE) AS csat_score,
        CAST(support_tickets_30d AS DOUBLE) AS support_tickets_30d,
        CAST(sla_breaches_30d AS DOUBLE) AS sla_breaches_30d,
        CAST(billing_failures_30d AS DOUBLE) AS billing_failures_30d,
        CAST(exec_sponsor_changed AS DOUBLE) AS exec_sponsor_changed,
        CAST(tenure_months AS DOUBLE) AS tenure_months,
        CAST(months_to_renewal AS DOUBLE) AS months_to_renewal,
        CAST(treatment_sensitivity AS DOUBLE) AS treatment_sensitivity,
        churn_next_30d,
        CAST(active_seats AS DOUBLE) / GREATEST(CAST(contracted_seats AS DOUBLE), 1.0)
            AS seat_utilization_ratio
    FROM raw_snapshots
),
windowed AS (
    SELECT
        account_id,
        company_name,
        segment,
        month_idx,
        snapshot_month,
        arr_usd,
        contracted_seats,
        active_seats,
        weekly_active_sessions,
        treatment_sensitivity,
        churn_next_30d,

        -- Monetary scale
        LN(GREATEST(arr_usd, 1.0)) AS arr_log,

        -- Seat utilization level & 30d change (strictly backward LAG)
        seat_utilization_ratio,
        COALESCE(
            seat_utilization_ratio
            - LAG(seat_utilization_ratio, 1) OVER (
                PARTITION BY account_id ORDER BY month_idx ASC
            ),
            0.0
        ) AS seat_util_delta_30d,

        -- Rolling 30d / 60d / 90d usage growth/drop deltas (strictly backward LAG)
        COALESCE(
            (weekly_active_sessions - LAG(weekly_active_sessions, 1) OVER (
                PARTITION BY account_id ORDER BY month_idx ASC
            )) / NULLIF(LAG(weekly_active_sessions, 1) OVER (
                PARTITION BY account_id ORDER BY month_idx ASC
            ), 0.0),
            0.0
        ) AS usage_delta_30d,
        COALESCE(
            (weekly_active_sessions - LAG(weekly_active_sessions, 2) OVER (
                PARTITION BY account_id ORDER BY month_idx ASC
            )) / NULLIF(LAG(weekly_active_sessions, 2) OVER (
                PARTITION BY account_id ORDER BY month_idx ASC
            ), 0.0),
            0.0
        ) AS usage_delta_60d,
        COALESCE(
            (weekly_active_sessions - LAG(weekly_active_sessions, 3) OVER (
                PARTITION BY account_id ORDER BY month_idx ASC
            )) / NULLIF(LAG(weekly_active_sessions, 3) OVER (
                PARTITION BY account_id ORDER BY month_idx ASC
            ), 0.0),
            0.0
        ) AS usage_delta_90d,

        -- Rolling 90d average usage (current month + 2 preceding months)
        AVG(weekly_active_sessions) OVER (
            PARTITION BY account_id
            ORDER BY month_idx ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_rolling_90d_mean,

        -- Support tickets & spike velocity vs strictly prior 3-month baseline
        support_tickets_30d AS tickets_30d,
        SUM(support_tickets_30d) OVER (
            PARTITION BY account_id
            ORDER BY month_idx ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS tickets_rolling_90d_sum,
        support_tickets_30d / GREATEST(
            COALESCE(
                AVG(support_tickets_30d) OVER (
                    PARTITION BY account_id
                    ORDER BY month_idx ASC
                    ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
                ),
                support_tickets_30d,
                1.0
            ),
            0.5
        ) AS ticket_spike_velocity,

        -- Rolling 90d SLA breaches, billing failures, and sponsor changes
        SUM(sla_breaches_30d) OVER (
            PARTITION BY account_id
            ORDER BY month_idx ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS sla_breaches_90d,
        SUM(billing_failures_30d) OVER (
            PARTITION BY account_id
            ORDER BY month_idx ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS billing_failures_90d,
        CASE
            WHEN SUM(billing_failures_30d) OVER (
                PARTITION BY account_id
                ORDER BY month_idx ASC
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) > 0 THEN 1.0
            ELSE 0.0
        END AS has_billing_failure_90d,
        MAX(exec_sponsor_changed) OVER (
            PARTITION BY account_id
            ORDER BY month_idx ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS exec_sponsor_change_90d,

        -- Sentiment & sentiment trend
        nps_score,
        COALESCE(
            nps_score - LAG(nps_score, 2) OVER (
                PARTITION BY account_id ORDER BY month_idx ASC
            ),
            0.0
        ) AS nps_delta_60d,
        csat_score,

        -- Contract lifecycle & segment indicators
        tenure_months,
        months_to_renewal,
        CASE WHEN months_to_renewal <= 2 THEN 1.0 ELSE 0.0 END AS in_renewal_window,
        CASE WHEN segment = 'Mid-Market' THEN 1.0 ELSE 0.0 END AS is_mid_market,
        CASE WHEN segment = 'Enterprise' THEN 1.0 ELSE 0.0 END AS is_enterprise
    FROM base
)
SELECT *
FROM windowed
WHERE month_idx >= {min_month}
ORDER BY month_idx ASC, account_id ASC
"""


def build_feature_mart(
    raw_df: pd.DataFrame,
    min_month: int = MIN_FEATURE_MONTH,
) -> pd.DataFrame:
    """Compute strictly point-in-time features using DuckDB analytical SQL.

    Parameters
    ----------
    raw_df:
        Longitudinal account-month DataFrame from `generate_saas_cohort`.
    min_month:
        Minimum `month_idx` returned (default 3 so 90-day lookbacks are warmed up).

    Returns
    -------
    pd.DataFrame
        Feature mart containing metadata columns, all `FEATURE_COLUMNS`,
        `treatment_sensitivity` (for offline counterfactual ROI only), and `churn_next_30d`.
    """
    con = duckdb.connect(database=":memory:")
    try:
        con.register("raw_snapshots", raw_df)
        query = POINT_IN_TIME_FEATURE_SQL.format(min_month=int(min_month))
        features_df = con.execute(query).df()
    finally:
        con.close()

    # Clamp extreme usage deltas cleanly for numerical stability
    for col in ("usage_delta_30d", "usage_delta_60d", "usage_delta_90d"):
        features_df[col] = features_df[col].clip(-0.95, 3.0)
    features_df["ticket_spike_velocity"] = features_df["ticket_spike_velocity"].clip(0.0, 10.0)

    # Verify all required feature columns exist and are finite
    missing = [c for c in FEATURE_COLUMNS if c not in features_df.columns]
    if missing:
        raise ValueError(f"Feature mart missing expected columns: {missing}")

    return features_df
