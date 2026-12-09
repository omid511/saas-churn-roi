"""FastAPI decision service and executive what-if dashboard backend."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from saas_churn_roi import __version__
from saas_churn_roi.artifacts import (
    PipelineBundle,
    extract_live_probs,
    load_or_build_bundle,
    score_single_account_features,
)
from saas_churn_roi.config import DEFAULT_ARTIFACTS_DIR, PolicyConfig
from saas_churn_roi.optimizer import benchmark_retention_policies

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AccountScoreRequest(BaseModel):
    """Single-account payload for real-time calibrated scoring + TreeSHAP explanation."""

    account_id: str = Field(default="ACC-CUSTOM", description="Optional account identifier")
    company_name: str = Field(default="Custom Evaluation Co.", description="Account display name")
    segment: Literal["SMB", "Mid-Market", "Enterprise"] = Field(default="Enterprise")
    arr_usd: float = Field(default=145_000.0, gt=0.0, le=5_000_000.0)
    seat_utilization_ratio: float = Field(default=0.38, ge=0.01, le=1.0)
    seat_util_delta_30d: float = Field(default=-0.12, ge=-1.0, le=1.0)
    usage_delta_30d: float = Field(default=-0.22, ge=-0.95, le=3.0)
    usage_delta_60d: float = Field(default=-0.38, ge=-0.95, le=3.0)
    usage_delta_90d: float = Field(default=-0.42, ge=-0.95, le=3.0)
    usage_rolling_90d_mean: float = Field(default=840.0, ge=0.0)
    tickets_30d: int = Field(default=9, ge=0, le=500)
    tickets_rolling_90d_sum: int = Field(default=18, ge=0, le=1500)
    ticket_spike_velocity: float = Field(default=2.4, ge=0.0, le=10.0)
    sla_breaches_90d: int = Field(default=3, ge=0, le=100)
    billing_failures_90d: int = Field(default=1, ge=0, le=10)
    exec_sponsor_change_90d: int = Field(default=1, ge=0, le=1)
    nps_score: int = Field(default=-15, ge=-100, le=100)
    nps_delta_60d: int = Field(default=-28, ge=-200, le=200)
    csat_score: float = Field(default=2.9, ge=1.0, le=5.0)
    tenure_months: int = Field(default=14, ge=0, le=240)
    months_to_renewal: int = Field(default=1, ge=0, le=36)


class SimulateRequest(BaseModel):
    """Interactive what-if parameters for retention ROI simulation."""

    budget_usd: float = Field(default=22_000.0, ge=0.0, le=500_000.0)
    max_csm_cases: int = Field(default=28, ge=0, le=500)
    csm_unit_cost: float = Field(default=650.0, ge=50.0, le=10_000.0)
    csm_save_lift: float = Field(default=0.34, ge=0.05, le=0.85)
    discount_rate: float = Field(default=0.12, ge=0.02, le=0.50)
    discount_admin_cost: float = Field(default=200.0, ge=0.0, le=5_000.0)
    discount_save_lift: float = Field(default=0.50, ge=0.05, le=0.90)


def create_app(
    bundle: PipelineBundle | None = None,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> FastAPI:
    """Create and configure the SaaS Churn ROI FastAPI application."""
    app = FastAPI(
        title="SaaS Churn ROI — Calibrated Retention & LTV Decision Engine",
        version=__version__,
        description=(
            "Calibrated B2B SaaS churn risk scoring, TreeSHAP risk driver explanation, "
            "and budget-constrained Expected Net Retained ARR optimization."
        ),
    )

    state: dict[str, PipelineBundle | None] = {"bundle": bundle}

    def get_bundle() -> PipelineBundle:
        if state["bundle"] is None:
            state["bundle"] = load_or_build_bundle(artifacts_dir=artifacts_dir)
        return state["bundle"]

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        b = get_bundle()
        lgbm_metrics = b.eval_results["holdout_evaluation"]["models"]["lightgbm_calibrated"]["metrics"]
        return {
            "status": "ok",
            "version": __version__,
            "model_ready": True,
            "live_accounts": int(len(b.live_scored_df)),
            "holdout_roc_auc": lgbm_metrics["roc_auc"]["point"],
            "holdout_ece": lgbm_metrics["ece"]["point"],
        }

    @app.get("/api/metrics")
    def get_metrics() -> dict[str, Any]:
        b = get_bundle()
        return b.eval_results

    @app.get("/api/accounts")
    def list_accounts(
        segment: Literal["all", "SMB", "Mid-Market", "Enterprise"] = Query(default="all"),
        risk_tier: Literal["all", "Critical", "High", "Medium", "Low"] = Query(default="all"),
        sort_by: Literal["expected_at_risk_arr_usd", "churn_prob", "arr_usd", "expected_net_retained_arr_usd"] = Query(
            default="expected_at_risk_arr_usd"
        ),
        limit: int = Query(default=40, ge=1, le=200),
    ) -> dict[str, Any]:
        b = get_bundle()
        df = b.live_scored_df

        if segment != "all":
            df = df[df["segment"] == segment]
        if risk_tier != "all":
            df = df[df["risk_tier"] == risk_tier]

        total_matching = int(len(df))
        df_sorted = df.sort_values(sort_by, ascending=False).head(limit)

        accounts: list[dict[str, Any]] = []
        for row in df_sorted.itertuples(index=False):
            acc_id = str(row.account_id)
            expl = b.live_explanations.get(acc_id, {})
            accounts.append(
                {
                    "account_id": acc_id,
                    "company_name": str(row.company_name),
                    "segment": str(row.segment),
                    "snapshot_month": str(row.snapshot_month),
                    "arr_usd": round(float(row.arr_usd), 2),
                    "churn_prob": round(float(row.churn_prob), 4),
                    "risk_tier": str(row.risk_tier),
                    "expected_at_risk_arr_usd": round(float(row.expected_at_risk_arr_usd), 2),
                    "recommended_action": str(row.action),
                    "action_cost_usd": round(float(row.action_cost_usd), 2),
                    "expected_net_retained_arr_usd": round(float(row.expected_net_retained_arr_usd), 2),
                    "months_to_renewal": int(round(float(row.months_to_renewal))),
                    "seat_utilization_ratio": round(float(row.seat_utilization_ratio), 3),
                    "usage_delta_60d": round(float(row.usage_delta_60d), 3),
                    "billing_failures_90d": int(round(float(row.billing_failures_90d))),
                    "sla_breaches_90d": int(round(float(row.sla_breaches_90d))),
                    "nps_score": int(round(float(row.nps_score))),
                    "top_risk_drivers": expl.get("top_risk_drivers", []),
                    "top_protective_factors": expl.get("top_protective_factors", []),
                }
            )

        return {
            "total_matching": total_matching,
            "returned": len(accounts),
            "accounts": accounts,
        }

    @app.post("/api/score")
    def score_account(req: AccountScoreRequest) -> dict[str, Any]:
        b = get_bundle()
        features_row = {
            "arr_log": math.log(max(req.arr_usd, 1.0)),
            "seat_utilization_ratio": req.seat_utilization_ratio,
            "seat_util_delta_30d": req.seat_util_delta_30d,
            "usage_delta_30d": req.usage_delta_30d,
            "usage_delta_60d": req.usage_delta_60d,
            "usage_delta_90d": req.usage_delta_90d,
            "usage_rolling_90d_mean": req.usage_rolling_90d_mean,
            "tickets_30d": float(req.tickets_30d),
            "tickets_rolling_90d_sum": float(req.tickets_rolling_90d_sum),
            "ticket_spike_velocity": req.ticket_spike_velocity,
            "sla_breaches_90d": float(req.sla_breaches_90d),
            "billing_failures_90d": float(req.billing_failures_90d),
            "has_billing_failure_90d": 1.0 if req.billing_failures_90d > 0 else 0.0,
            "exec_sponsor_change_90d": float(req.exec_sponsor_change_90d),
            "nps_score": float(req.nps_score),
            "nps_delta_60d": float(req.nps_delta_60d),
            "csat_score": req.csat_score,
            "tenure_months": float(req.tenure_months),
            "months_to_renewal": float(req.months_to_renewal),
            "in_renewal_window": 1.0 if req.months_to_renewal <= 2 else 0.0,
            "is_mid_market": 1.0 if req.segment == "Mid-Market" else 0.0,
            "is_enterprise": 1.0 if req.segment == "Enterprise" else 0.0,
        }
        result = score_single_account_features(b, features_row=features_row, arr_usd=req.arr_usd)
        return {
            "account_id": req.account_id,
            "company_name": req.company_name,
            "segment": req.segment,
            **result,
        }

    @app.post("/api/simulate")
    def simulate_retention(req: SimulateRequest) -> dict[str, Any]:
        b = get_bundle()
        cfg = PolicyConfig(
            budget_usd=req.budget_usd,
            max_csm_cases=req.max_csm_cases,
            csm_unit_cost=req.csm_unit_cost,
            csm_save_lift=req.csm_save_lift,
            discount_rate=req.discount_rate,
            discount_admin_cost=req.discount_admin_cost,
            discount_save_lift=req.discount_save_lift,
        )
        cal_p, heur_p = extract_live_probs(b)
        sim = benchmark_retention_policies(
            b.live_scored_df,
            calibrated_prob=cal_p,
            heuristic_prob=heur_p,
            config=cfg,
            per_month=False,
        )
        opt_df = sim.pop("optimal_allocation")
        targeted = (
            opt_df[opt_df["action"] != "none"]
            .sort_values("expected_net_retained_arr_usd", ascending=False)
            .head(15)
        )
        sim["top_prioritized_actions"] = [
            {
                "account_id": str(r.account_id),
                "company_name": str(r.company_name),
                "segment": str(r.segment),
                "arr_usd": round(float(r.arr_usd), 2),
                "churn_prob": round(float(r.churn_prob), 4),
                "action": str(r.action),
                "action_cost_usd": round(float(r.action_cost_usd), 2),
                "expected_net_retained_arr_usd": round(float(r.expected_net_retained_arr_usd), 2),
            }
            for r in targeted.itertuples(index=False)
        ]
        return sim

    return app


app = create_app()
