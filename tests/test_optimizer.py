"""Tests for the budget- and capacity-constrained MILP Retention ROI Optimizer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from saas_churn_roi.artifacts import PipelineBundle
from saas_churn_roi.config import PolicyConfig
from saas_churn_roi.optimizer import optimize_retention_actions, recommend_single_account_action


def test_single_account_economics_selects_csm_over_expensive_enterprise_discount() -> None:
    cfg = PolicyConfig(
        csm_unit_cost=650.0,
        csm_save_lift=0.34,
        discount_rate=0.12,
        discount_admin_cost=200.0,
        discount_save_lift=0.50,
    )
    # Enterprise $180k ARR, 25% churn prob:
    # CSM EV = 180k * 0.25 * 0.34 - 650 = +$14,650
    # Discount EV = 180k * 0.25 * 0.50 - (21,600 + 200) = +$700
    rec = recommend_single_account_action(arr_usd=180_000.0, churn_prob=0.25, config=cfg)
    assert rec["recommended_action"] == "csm_outreach"
    assert rec["expected_net_retained_arr_usd"] > 14_000.0


def test_optimizer_enforces_budget_and_csm_capacity_strictly(bundle: PipelineBundle) -> None:
    live = bundle.live_scored_df
    probs = live["churn_prob"].to_numpy(dtype=float)

    for budget, csm_cap in [(5_000.0, 6), (18_000.0, 20), (45_000.0, 10)]:
        cfg = PolicyConfig(budget_usd=budget, max_csm_cases=csm_cap)
        alloc = optimize_retention_actions(live, probs, cfg)

        total_spend = float(alloc["action_cost_usd"].sum())
        csm_used = int((alloc["action"] == "csm_outreach").sum())
        assert total_spend <= budget + 1e-6
        assert csm_used <= csm_cap

        # Every chosen action must have strictly positive expected net retained ARR
        chosen = alloc[alloc["action"] != "none"]
        if not chosen.empty:
            assert (chosen["expected_net_retained_arr_usd"] > 0).all()


def test_zero_budget_assigns_no_interventions(bundle: PipelineBundle) -> None:
    live = bundle.live_scored_df
    probs = live["churn_prob"].to_numpy(dtype=float)
    cfg = PolicyConfig(budget_usd=0.0, max_csm_cases=25)
    alloc = optimize_retention_actions(live, probs, cfg)

    assert (alloc["action"] == "none").all()
    assert float(alloc["action_cost_usd"].sum()) == 0.0
    assert float(alloc["expected_net_retained_arr_usd"].sum()) == 0.0


def test_ev_optimizer_dominates_naive_policies_on_holdout(bundle: PipelineBundle) -> None:
    roi = bundle.eval_results["roi_policy_benchmark"]
    by_key = {p["policy_key"]: p for p in roi["policies"]}

    no_int = by_key["no_intervention"]
    heur = by_key["heuristic_rules"]
    topk = by_key["top_k_churn_risk"]
    rev = by_key["expected_value_optimizer"]

    assert no_int["expected_net_retained_arr_usd"] == 0.0
    assert rev["expected_net_retained_arr_usd"] > topk["expected_net_retained_arr_usd"]
    assert rev["expected_net_retained_arr_usd"] > heur["expected_net_retained_arr_usd"]
    assert rev["realized_net_retained_arr_usd"] > topk["realized_net_retained_arr_usd"]
    assert rev["realized_net_retained_arr_usd"] > heur["realized_net_retained_arr_usd"]
    assert rev["realized_roi_multiple"] > 1.5
    assert rev["total_spend_usd"] <= roi["total_budget_cap_usd"] + 1e-6


def test_milp_prefers_high_arr_over_low_arr_at_equal_risk() -> None:
    df = pd.DataFrame(
        {
            "account_id": ["LOW_ARR", "HIGH_ARR"],
            "arr_usd": [6_000.0, 220_000.0],
        }
    )
    probs = np.array([0.45, 0.40])
    cfg = PolicyConfig(budget_usd=700.0, max_csm_cases=1, csm_unit_cost=650.0)
    alloc = optimize_retention_actions(df, probs, cfg)

    action_by_id = dict(zip(alloc["account_id"], alloc["action"], strict=True))
    assert action_by_id["HIGH_ARR"] == "csm_outreach"
    assert action_by_id["LOW_ARR"] == "none"
