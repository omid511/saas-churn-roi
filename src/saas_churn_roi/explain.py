"""Per-account TreeSHAP explainability with plain-English business risk drivers."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier

from saas_churn_roi.config import FEATURE_COLUMNS


def _format_business_label(feature: str, value: float, shap_val: float) -> str:
    """Translate a (feature, value, shap_value) triple into plain-English executive text."""
    is_risk = shap_val > 0

    if feature == "usage_delta_60d":
        pct = abs(value) * 100.0
        if value < -0.02:
            return f"Usage dropped {pct:.0f}% over 60d"
        if value > 0.02:
            return f"Usage grew {pct:.0f}% over 60d"
        return "Flat product usage over 60d"

    if feature == "usage_delta_30d":
        pct = abs(value) * 100.0
        if value < -0.02:
            return f"Usage dropped {pct:.0f}% over 30d"
        if value > 0.02:
            return f"Usage grew {pct:.0f}% over 30d"
        return "Stable 30d usage"

    if feature == "usage_delta_90d":
        pct = abs(value) * 100.0
        if value < -0.02:
            return f"Usage declined {pct:.0f}% over 90d"
        if value > 0.02:
            return f"Usage expanded {pct:.0f}% over 90d"
        return "Steady 90d usage trend"

    if feature == "seat_utilization_ratio":
        pct = value * 100.0
        if is_risk:
            return f"Low seat utilization ({pct:.0f}% of licensed seats)"
        return f"Strong seat utilization ({pct:.0f}% of licensed seats)"

    if feature == "seat_util_delta_30d":
        pts = abs(value) * 100.0
        if value < -0.01:
            return f"Seat utilization fell {pts:.0f} pts in 30d"
        if value > 0.01:
            return f"Seat utilization rose {pts:.0f} pts in 30d"
        return "Stable seat utilization over 30d"

    if feature == "billing_failures_90d":
        n = int(round(value))
        if n == 0:
            return "Zero billing failures in last 90d"
        noun = "failure" if n == 1 else "failures"
        return f"{n} billing {noun} in last 90d"

    if feature == "has_billing_failure_90d":
        return (
            "Recent payment failure in last 90d"
            if value >= 0.5
            else "Clean payment history in last 90d"
        )

    if feature == "ticket_spike_velocity":
        if value >= 1.5:
            return f"Support tickets spiked {value:.1f}x vs 90d baseline"
        return f"Normal support ticket velocity ({value:.1f}x baseline)"

    if feature == "tickets_30d":
        n = int(round(value))
        return f"{n} support tickets opened in last 30d"

    if feature == "tickets_rolling_90d_sum":
        n = int(round(value))
        return f"{n} cumulative support tickets in 90d"

    if feature == "sla_breaches_90d":
        n = int(round(value))
        if n == 0:
            return "Zero SLA breaches in last 90d"
        noun = "breach" if n == 1 else "breaches"
        return f"{n} support SLA {noun} in last 90d"

    if feature == "exec_sponsor_change_90d":
        return (
            "Executive sponsor changed in last 90d"
            if value >= 0.5
            else "Stable executive sponsorship"
        )

    if feature == "months_to_renewal":
        m = int(round(value))
        if m == 0:
            return "Contract renews this month"
        noun = "month" if m == 1 else "months"
        return f"Contract renewal in {m} {noun}"

    if feature == "in_renewal_window":
        return (
            "Inside 60-day contract renewal window"
            if value >= 0.5
            else "Outside active renewal window"
        )

    if feature == "nps_score":
        score = int(round(value))
        if score < 0:
            return f"Detractor NPS score ({score:+d})"
        if score >= 30:
            return f"Promoter NPS score ({score:+d})"
        return f"Passive NPS score ({score:+d})"

    if feature == "nps_delta_60d":
        delta = int(round(value))
        if delta < -5:
            return f"NPS dropped {abs(delta)} pts over 60d"
        if delta > 5:
            return f"NPS improved +{delta} pts over 60d"
        return "Stable NPS trend over 60d"

    if feature == "csat_score":
        if value < 3.3:
            return f"Low CSAT score ({value:.1f}/5.0)"
        return f"Healthy CSAT score ({value:.1f}/5.0)"

    if feature == "tenure_months":
        m = int(round(value))
        if m <= 4:
            return f"Early onboarding tenure ({m} months)"
        return f"Established customer tenure ({m} months)"

    if feature == "arr_log":
        arr = math.exp(value)
        return f"Account scale (${arr:,.0f} ARR)"

    if feature == "usage_rolling_90d_mean":
        return f"90d average weekly sessions ({value:,.0f})"

    if feature == "is_enterprise":
        return "Enterprise account segment" if value >= 0.5 else "Non-Enterprise segment"

    if feature == "is_mid_market":
        return "Mid-Market account segment" if value >= 0.5 else "Non-Mid-Market segment"

    return f"{feature.replace('_', ' ').title()}: {value:.2f}"


class ChurnExplainer:
    """Fast TreeSHAP explainer producing structured business drivers per account."""

    def __init__(
        self,
        lgbm_model: LGBMClassifier,
        feature_columns: list[str] | None = None,
    ) -> None:
        self.feature_columns = list(feature_columns or FEATURE_COLUMNS)
        self.explainer = shap.TreeExplainer(lgbm_model)

    def _compute_shap_matrix(self, X: pd.DataFrame) -> tuple[float, np.ndarray]:
        X_ordered = X[self.feature_columns]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="LightGBM binary classifier with TreeExplainer shap values output has changed",
                category=UserWarning,
            )
            raw_shap = self.explainer.shap_values(X_ordered)
        expected = self.explainer.expected_value

        # Handle binary classifier return formats across shap versions
        if isinstance(raw_shap, list):
            shap_pos = np.asarray(raw_shap[1], dtype=float)
            base_val = float(expected[1]) if isinstance(expected, (list, np.ndarray)) else float(expected)
        else:
            arr = np.asarray(raw_shap, dtype=float)
            if arr.ndim == 3:
                shap_pos = arr[:, :, 1]
                base_val = float(expected[1]) if isinstance(expected, (list, np.ndarray)) else float(expected)
            else:
                shap_pos = arr
                base_val = float(expected[-1]) if isinstance(expected, (list, np.ndarray)) else float(expected)

        return base_val, shap_pos

    def explain_batch(
        self,
        X: pd.DataFrame,
        top_k_risk: int = 3,
        top_k_protective: int = 2,
    ) -> list[dict[str, Any]]:
        """Compute TreeSHAP drivers for each row in X."""
        if X.empty:
            return []

        base_log_odds, shap_matrix = self._compute_shap_matrix(X)
        base_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, base_log_odds))))
        X_vals = X[self.feature_columns].to_numpy(dtype=float)

        results: list[dict[str, Any]] = []
        for row_idx in range(len(X)):
            row_shap = shap_matrix[row_idx]
            row_x = X_vals[row_idx]

            # Build candidate drivers
            pos_items: list[dict[str, Any]] = []
            neg_items: list[dict[str, Any]] = []
            for feat_idx, feat_name in enumerate(self.feature_columns):
                sv = float(row_shap[feat_idx])
                fv = float(row_x[feat_idx])
                if abs(sv) < 1e-4:
                    continue
                item = {
                    "feature": feat_name,
                    "value": round(fv, 4),
                    "shap_log_odds": round(sv, 4),
                    "direction": "risk" if sv > 0 else "protective",
                    "label": _format_business_label(feat_name, fv, sv),
                }
                if sv > 0:
                    pos_items.append(item)
                else:
                    neg_items.append(item)

            pos_items.sort(key=lambda d: d["shap_log_odds"], reverse=True)
            neg_items.sort(key=lambda d: d["shap_log_odds"])

            results.append(
                {
                    "base_log_odds": round(base_log_odds, 4),
                    "base_churn_rate": round(base_prob, 4),
                    "top_risk_drivers": pos_items[:top_k_risk],
                    "top_protective_factors": neg_items[:top_k_protective],
                }
            )

        return results

    def explain_one(
        self,
        row: pd.DataFrame,
        top_k_risk: int = 4,
        top_k_protective: int = 3,
    ) -> dict[str, Any]:
        """Compute TreeSHAP drivers for a single-row DataFrame."""
        return self.explain_batch(row.iloc[:1], top_k_risk=top_k_risk, top_k_protective=top_k_protective)[0]
