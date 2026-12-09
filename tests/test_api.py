"""FastAPI endpoint integration tests for SaaS Churn ROI."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_and_dashboard_endpoints(client: TestClient) -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    payload = r_health.json()
    assert payload["status"] == "ok"
    assert payload["model_ready"] is True
    assert payload["holdout_roc_auc"] > 0.75

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "SaaS Churn ROI" in r_ui.text
    assert "/api/simulate" in r_ui.text


def test_metrics_endpoint_returns_full_benchmarks(client: TestClient) -> None:
    r = client.get("/api/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "dataset" in data
    assert "expanding_window_cv" in data
    assert "holdout_evaluation" in data
    assert "roi_policy_benchmark" in data
    assert len(data["roi_policy_benchmark"]["policies"]) == 4


def test_accounts_endpoint_filters_and_includes_shap(client: TestClient) -> None:
    r = client.get("/api/accounts", params={"segment": "Enterprise", "limit": 10})
    assert r.status_code == 200
    data = r.json()
    assert 1 <= data["returned"] <= 10
    for acc in data["accounts"]:
        assert acc["segment"] == "Enterprise"
        assert "top_risk_drivers" in acc
        assert "top_protective_factors" in acc
        assert 0.0 <= acc["churn_prob"] <= 1.0


def test_score_endpoint_realtime_and_risk_ordering(client: TestClient) -> None:
    high_risk_payload = {
        "company_name": "At-Risk Enterprise Corp",
        "segment": "Enterprise",
        "arr_usd": 210_000.0,
        "seat_utilization_ratio": 0.30,
        "usage_delta_30d": -0.25,
        "usage_delta_60d": -0.44,
        "usage_delta_90d": -0.50,
        "ticket_spike_velocity": 2.9,
        "sla_breaches_90d": 4,
        "billing_failures_90d": 2,
        "exec_sponsor_change_90d": 1,
        "nps_score": -25,
        "csat_score": 2.5,
        "months_to_renewal": 1,
    }
    low_risk_payload = {
        "company_name": "Thriving Enterprise Corp",
        "segment": "Enterprise",
        "arr_usd": 210_000.0,
        "seat_utilization_ratio": 0.90,
        "usage_delta_30d": 0.08,
        "usage_delta_60d": 0.14,
        "usage_delta_90d": 0.20,
        "ticket_spike_velocity": 0.9,
        "sla_breaches_90d": 0,
        "billing_failures_90d": 0,
        "exec_sponsor_change_90d": 0,
        "nps_score": 58,
        "csat_score": 4.7,
        "months_to_renewal": 10,
    }

    r_hi = client.post("/api/score", json=high_risk_payload)
    r_lo = client.post("/api/score", json=low_risk_payload)
    assert r_hi.status_code == 200
    assert r_lo.status_code == 200

    hi = r_hi.json()
    lo = r_lo.json()
    assert hi["calibrated_churn_prob"] > lo["calibrated_churn_prob"] + 0.30
    assert hi["recommended_action"] in {"csm_outreach", "discount_offer"}
    assert len(hi["explanation"]["top_risk_drivers"]) >= 2


def test_simulate_endpoint_enforces_constraints_and_beats_topk(client: TestClient) -> None:
    r = client.post(
        "/api/simulate",
        json={
            "budget_usd": 12_000.0,
            "max_csm_cases": 14,
            "csm_unit_cost": 650.0,
            "csm_save_lift": 0.35,
            "discount_rate": 0.12,
            "discount_save_lift": 0.50,
        },
    )
    assert r.status_code == 200
    sim = r.json()
    by_key = {p["policy_key"]: p for p in sim["policies"]}
    rev = by_key["expected_value_optimizer"]
    topk = by_key["top_k_churn_risk"]

    assert rev["total_spend_usd"] <= 12_000.0 + 1e-6
    assert rev["csm_outreach_count"] <= 14
    assert rev["expected_net_retained_arr_usd"] >= topk["expected_net_retained_arr_usd"]
    assert len(sim["top_prioritized_actions"]) > 0
