"""Tests for per-account TreeSHAP explainability and plain-English driver generation."""

from __future__ import annotations

import math

import pandas as pd

from saas_churn_roi.artifacts import PipelineBundle, score_single_account_features
from saas_churn_roi.config import FEATURE_COLUMNS


def test_batch_shap_explanation_structure(bundle: PipelineBundle) -> None:
    sample = bundle.live_scored_df[FEATURE_COLUMNS].head(8)
    explanations = bundle.explainer.explain_batch(sample, top_k_risk=3, top_k_protective=2)
    assert len(explanations) == 8

    for expl in explanations:
        assert 0.0 < expl["base_churn_rate"] < 1.0
        assert len(expl["top_risk_drivers"]) <= 3
        assert len(expl["top_protective_factors"]) <= 2
        for item in expl["top_risk_drivers"]:
            assert item["direction"] == "risk"
            assert item["shap_log_odds"] > 0
            assert isinstance(item["label"], str) and len(item["label"]) >= 5
        for item in expl["top_protective_factors"]:
            assert item["direction"] == "protective"
            assert item["shap_log_odds"] < 0
            assert isinstance(item["label"], str) and len(item["label"]) >= 5


def test_distressed_vs_healthy_account_drivers_and_probability(bundle: PipelineBundle) -> None:
    distressed = {
        "arr_log": math.log(180_000.0),
        "seat_utilization_ratio": 0.28,
        "seat_util_delta_30d": -0.18,
        "usage_delta_30d": -0.32,
        "usage_delta_60d": -0.45,
        "usage_delta_90d": -0.52,
        "usage_rolling_90d_mean": 450.0,
        "tickets_30d": 14.0,
        "tickets_rolling_90d_sum": 28.0,
        "ticket_spike_velocity": 3.1,
        "sla_breaches_90d": 4.0,
        "billing_failures_90d": 2.0,
        "has_billing_failure_90d": 1.0,
        "exec_sponsor_change_90d": 1.0,
        "nps_score": -35.0,
        "nps_delta_60d": -40.0,
        "csat_score": 2.4,
        "tenure_months": 11.0,
        "months_to_renewal": 1.0,
        "in_renewal_window": 1.0,
        "is_mid_market": 0.0,
        "is_enterprise": 1.0,
    }
    healthy = {
        "arr_log": math.log(180_000.0),
        "seat_utilization_ratio": 0.91,
        "seat_util_delta_30d": 0.04,
        "usage_delta_30d": 0.12,
        "usage_delta_60d": 0.18,
        "usage_delta_90d": 0.22,
        "usage_rolling_90d_mean": 2100.0,
        "tickets_30d": 1.0,
        "tickets_rolling_90d_sum": 3.0,
        "ticket_spike_velocity": 0.8,
        "sla_breaches_90d": 0.0,
        "billing_failures_90d": 0.0,
        "has_billing_failure_90d": 0.0,
        "exec_sponsor_change_90d": 0.0,
        "nps_score": 62.0,
        "nps_delta_60d": 8.0,
        "csat_score": 4.7,
        "tenure_months": 28.0,
        "months_to_renewal": 9.0,
        "in_renewal_window": 0.0,
        "is_mid_market": 0.0,
        "is_enterprise": 1.0,
    }

    res_bad = score_single_account_features(bundle, distressed, arr_usd=180_000.0)
    res_good = score_single_account_features(bundle, healthy, arr_usd=180_000.0)

    assert res_bad["calibrated_churn_prob"] > res_good["calibrated_churn_prob"] + 0.30
    assert len(res_bad["explanation"]["top_risk_drivers"]) >= 3

    combined_labels = " | ".join(d["label"].lower() for d in res_bad["explanation"]["top_risk_drivers"])
    assert any(
        kw in combined_labels
        for kw in ("usage", "billing", "renewal", "seat", "sla", "sponsor")
    )
    assert isinstance(pd.DataFrame(res_bad["explanation"]["top_risk_drivers"]), pd.DataFrame)
