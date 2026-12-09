"""Shared configuration, feature definitions, and default policy parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_EVAL_RESULTS_PATH = PROJECT_ROOT / "eval" / "results.json"

# Temporal split boundaries (strictly ordered by month_idx, zero overlap)
# Raw snapshots span month_idx 0..17 (18 monthly snapshots).
# Months 0..2 warm up 90-day rolling DuckDB windows.
# Month 17 is the live active scoring snapshot (unlabeled future).
MIN_FEATURE_MONTH = 3
TRAIN_MAX_MONTH = 10
CAL_MIN_MONTH = 11
CAL_MAX_MONTH = 12
TEST_MIN_MONTH = 13
TEST_MAX_MONTH = 16
LIVE_SNAPSHOT_MONTH = 17

TARGET_COL = "churn_next_30d"

FEATURE_COLUMNS: list[str] = [
    "arr_log",
    "seat_utilization_ratio",
    "seat_util_delta_30d",
    "usage_delta_30d",
    "usage_delta_60d",
    "usage_delta_90d",
    "usage_rolling_90d_mean",
    "tickets_30d",
    "tickets_rolling_90d_sum",
    "ticket_spike_velocity",
    "sla_breaches_90d",
    "billing_failures_90d",
    "has_billing_failure_90d",
    "exec_sponsor_change_90d",
    "nps_score",
    "nps_delta_60d",
    "csat_score",
    "tenure_months",
    "months_to_renewal",
    "in_renewal_window",
    "is_mid_market",
    "is_enterprise",
]

SEGMENTS: tuple[str, ...] = ("SMB", "Mid-Market", "Enterprise")


@dataclass(frozen=True)
class PolicyConfig:
    """Retention intervention economics and operational constraints."""

    budget_usd: float = 22_000.0
    max_csm_cases: int = 28
    csm_unit_cost: float = 650.0
    csm_save_lift: float = 0.34
    discount_rate: float = 0.12
    discount_admin_cost: float = 200.0
    discount_save_lift: float = 0.50
    heuristic_threshold: float = 0.42

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)
