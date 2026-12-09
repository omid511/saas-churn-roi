"""Budget- and capacity-constrained LTV & Retention ROI Optimizer.

Translates calibrated churn probabilities into dollar-optimal retention actions
(`none`, `csm_outreach`, `discount_offer`) via exact Mixed-Integer Linear Programming
(HiGHS via `scipy.optimize.milp`), maximizing Expected Net Retained ARR subject to
budget and CSM headcount constraints.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from saas_churn_roi.config import PolicyConfig

ACTIONS: tuple[str, ...] = ("none", "csm_outreach", "discount_offer")


def action_economics(
    arr_usd: np.ndarray,
    churn_prob: np.ndarray,
    config: PolicyConfig,
) -> dict[str, np.ndarray]:
    """Compute per-account cost and expected net retained ARR for each action."""
    arr = np.asarray(arr_usd, dtype=float)
    prob = np.clip(np.asarray(churn_prob, dtype=float), 0.0, 1.0)

    csm_cost = np.full_like(arr, float(config.csm_unit_cost), dtype=float)
    csm_gross = arr * prob * float(config.csm_save_lift)
    csm_net = csm_gross - csm_cost

    disc_cost = arr * float(config.discount_rate) + float(config.discount_admin_cost)
    disc_gross = arr * prob * float(config.discount_save_lift)
    disc_net = disc_gross - disc_cost

    return {
        "csm_cost": csm_cost,
        "csm_gross": csm_gross,
        "csm_net": csm_net,
        "discount_cost": disc_cost,
        "discount_gross": disc_gross,
        "discount_net": disc_net,
    }


def recommend_single_account_action(
    arr_usd: float,
    churn_prob: float,
    config: PolicyConfig,
) -> dict[str, Any]:
    """Unconstrained optimal action for a single account based on Expected Net Retained ARR."""
    econ = action_economics(np.array([arr_usd]), np.array([churn_prob]), config)
    candidates = [
        ("none", 0.0, 0.0, 0.0),
        ("csm_outreach", float(econ["csm_cost"][0]), float(econ["csm_gross"][0]), float(econ["csm_net"][0])),
        (
            "discount_offer",
            float(econ["discount_cost"][0]),
            float(econ["discount_gross"][0]),
            float(econ["discount_net"][0]),
        ),
    ]
    best_action, best_cost, best_gross, best_net = max(candidates, key=lambda x: x[3])
    return {
        "recommended_action": best_action,
        "action_cost_usd": round(best_cost, 2),
        "expected_gross_saved_arr_usd": round(best_gross, 2),
        "expected_net_retained_arr_usd": round(best_net, 2),
        "expected_roi_multiple": round(best_net / best_cost, 2) if best_cost > 0 else 0.0,
    }


def optimize_retention_actions(
    df: pd.DataFrame,
    churn_prob: np.ndarray,
    config: PolicyConfig,
) -> pd.DataFrame:
    """Solve the exact budget- and CSM-capacity-constrained retention allocation via MILP.

    Decision variables per account i:
      x_csm[i] in {0, 1}   -> assign `csm_outreach`
      x_disc[i] in {0, 1}  -> assign `discount_offer`
    Subject to:
      x_csm[i] + x_disc[i] <= 1                          (at most one action per account)
      sum_i (csm_cost[i] * x_csm[i] + disc_cost[i] * x_disc[i]) <= budget_usd
      sum_i x_csm[i] <= max_csm_cases
    Objective:
      maximize sum_i (csm_net[i] * x_csm[i] + disc_net[i] * x_disc[i])
    """
    n = len(df)
    out = df.copy().reset_index(drop=True)
    prob = np.clip(np.asarray(churn_prob, dtype=float), 0.0, 1.0)
    arr = out["arr_usd"].to_numpy(dtype=float)

    econ = action_economics(arr, prob, config)
    csm_cost = econ["csm_cost"]
    disc_cost = econ["discount_cost"]
    csm_net = econ["csm_net"]
    disc_net = econ["discount_net"]
    csm_gross = econ["csm_gross"]
    disc_gross = econ["discount_gross"]

    actions = np.full(n, "none", dtype=object)

    if n > 0 and config.budget_usd > 0:
        # Filter to accounts with at least one positive-EV affordable option for speed
        csm_elig = (csm_net > 0) & (csm_cost <= config.budget_usd) & (config.max_csm_cases > 0)
        disc_elig = (disc_net > 0) & (disc_cost <= config.budget_usd)
        active_idx = np.where(csm_elig | disc_elig)[0]

        if len(active_idx) > 0:
            m = len(active_idx)
            # Variables: [x_csm_0..x_csm_{m-1}, x_disc_0..x_disc_{m-1}]
            # milp minimizes c^T x, so negate net retained ARR
            c = np.concatenate([-csm_net[active_idx], -disc_net[active_idx]])
            integrality = np.ones(2 * m, dtype=int)
            ub = np.concatenate(
                [csm_elig[active_idx].astype(float), disc_elig[active_idx].astype(float)]
            )
            bounds = Bounds(lb=np.zeros(2 * m), ub=ub)

            # Build constraint matrix A with m + 2 rows:
            # Rows 0..m-1: x_csm[k] + x_disc[k] <= 1
            # Row m:       budget constraint
            # Row m+1:     CSM capacity constraint
            from scipy.sparse import lil_matrix

            A = lil_matrix((m + 2, 2 * m), dtype=float)
            for k in range(m):
                A[k, k] = 1.0
                A[k, m + k] = 1.0
                A[m, k] = csm_cost[active_idx[k]]
                A[m, m + k] = disc_cost[active_idx[k]]
                A[m + 1, k] = 1.0

            rhs = np.empty(m + 2, dtype=float)
            rhs[:m] = 1.0
            rhs[m] = float(config.budget_usd)
            rhs[m + 1] = float(max(0, config.max_csm_cases))

            constraints = LinearConstraint(A.tocsc(), lb=-np.inf, ub=rhs)
            res = milp(
                c=c,
                integrality=integrality,
                bounds=bounds,
                constraints=constraints,
                options={"disp": False},
            )

            if res.success and res.x is not None:
                sol = np.round(res.x).astype(int)
                for k, orig_i in enumerate(active_idx):
                    if sol[k] == 1:
                        actions[orig_i] = "csm_outreach"
                    elif sol[m + k] == 1:
                        actions[orig_i] = "discount_offer"
            else:
                # Deterministic greedy fallback sorted by net EV per dollar
                actions = _greedy_ev_fallback(
                    n, csm_cost, csm_net, disc_cost, disc_net, config
                )

    out["churn_prob"] = prob
    out["expected_at_risk_arr_usd"] = arr * prob
    out["action"] = actions
    out["action_cost_usd"] = np.where(
        actions == "csm_outreach",
        csm_cost,
        np.where(actions == "discount_offer", disc_cost, 0.0),
    )
    out["expected_gross_saved_arr_usd"] = np.where(
        actions == "csm_outreach",
        csm_gross,
        np.where(actions == "discount_offer", disc_gross, 0.0),
    )
    out["expected_net_retained_arr_usd"] = np.where(
        actions == "csm_outreach",
        csm_net,
        np.where(actions == "discount_offer", disc_net, 0.0),
    )
    return out


def _greedy_ev_fallback(
    n: int,
    csm_cost: np.ndarray,
    csm_net: np.ndarray,
    disc_cost: np.ndarray,
    disc_net: np.ndarray,
    config: PolicyConfig,
) -> np.ndarray:
    """Fallback marginal-EV-per-dollar greedy allocator if MILP does not converge."""
    actions = np.full(n, "none", dtype=object)
    candidates: list[tuple[float, int, str, float]] = []
    for i in range(n):
        if csm_net[i] > 0 and csm_cost[i] > 0:
            candidates.append((float(csm_net[i] / csm_cost[i]), i, "csm_outreach", float(csm_cost[i])))
        if disc_net[i] > 0 and disc_cost[i] > 0:
            candidates.append((float(disc_net[i] / disc_cost[i]), i, "discount_offer", float(disc_cost[i])))
    candidates.sort(key=lambda x: x[0], reverse=True)

    rem_budget = float(config.budget_usd)
    rem_csm = int(config.max_csm_cases)
    assigned: set[int] = set()
    for _, idx, act, cost in candidates:
        if idx in assigned or cost > rem_budget:
            continue
        if act == "csm_outreach" and rem_csm <= 0:
            continue
        actions[idx] = act
        assigned.add(idx)
        rem_budget -= cost
        if act == "csm_outreach":
            rem_csm -= 1
    return actions


def _apply_ranked_baseline_policy(
    df: pd.DataFrame,
    ranking_score: np.ndarray,
    calibrated_prob: np.ndarray,
    config: PolicyConfig,
    min_score: float = 0.0,
) -> pd.DataFrame:
    """Assign actions strictly by descending risk score (ignoring ARR economics)."""
    n = len(df)
    out = df.copy().reset_index(drop=True)
    arr = out["arr_usd"].to_numpy(dtype=float)
    prob = np.clip(np.asarray(calibrated_prob, dtype=float), 0.0, 1.0)
    score = np.asarray(ranking_score, dtype=float)
    econ = action_economics(arr, prob, config)

    actions = np.full(n, "none", dtype=object)
    rem_budget = float(config.budget_usd)
    rem_csm = int(config.max_csm_cases)

    order = np.argsort(-score)
    for i in order:
        if score[i] < min_score:
            break
        csm_c = float(econ["csm_cost"][i])
        disc_c = float(econ["discount_cost"][i])
        # Naive risk-first rule: use CSM outreach while slots & budget allow,
        # otherwise offer a discount if budget allows.
        if rem_csm > 0 and csm_c <= rem_budget:
            actions[i] = "csm_outreach"
            rem_csm -= 1
            rem_budget -= csm_c
        elif disc_c <= rem_budget:
            actions[i] = "discount_offer"
            rem_budget -= disc_c

    out["churn_prob"] = prob
    out["expected_at_risk_arr_usd"] = arr * prob
    out["action"] = actions
    out["action_cost_usd"] = np.where(
        actions == "csm_outreach",
        econ["csm_cost"],
        np.where(actions == "discount_offer", econ["discount_cost"], 0.0),
    )
    out["expected_gross_saved_arr_usd"] = np.where(
        actions == "csm_outreach",
        econ["csm_gross"],
        np.where(actions == "discount_offer", econ["discount_gross"], 0.0),
    )
    out["expected_net_retained_arr_usd"] = np.where(
        actions == "csm_outreach",
        econ["csm_net"],
        np.where(actions == "discount_offer", econ["discount_net"], 0.0),
    )
    return out


def _apply_no_intervention(
    df: pd.DataFrame,
    calibrated_prob: np.ndarray,
) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    arr = out["arr_usd"].to_numpy(dtype=float)
    prob = np.clip(np.asarray(calibrated_prob, dtype=float), 0.0, 1.0)
    out["churn_prob"] = prob
    out["expected_at_risk_arr_usd"] = arr * prob
    out["action"] = "none"
    out["action_cost_usd"] = 0.0
    out["expected_gross_saved_arr_usd"] = 0.0
    out["expected_net_retained_arr_usd"] = 0.0
    return out


def _summarize_allocation(
    alloc_df: pd.DataFrame,
    policy_key: str,
    policy_name: str,
    config: PolicyConfig,
    include_realized: bool = False,
) -> dict[str, Any]:
    """Aggregate dollar KPIs for an allocation table."""
    csm_count = int((alloc_df["action"] == "csm_outreach").sum())
    disc_count = int((alloc_df["action"] == "discount_offer").sum())
    spend = float(alloc_df["action_cost_usd"].sum())
    exp_gross = float(alloc_df["expected_gross_saved_arr_usd"].sum())
    exp_net = float(alloc_df["expected_net_retained_arr_usd"].sum())
    exp_roi = (exp_net / spend) if spend > 0 else 0.0

    summary: dict[str, Any] = {
        "policy_key": policy_key,
        "policy_name": policy_name,
        "accounts_targeted": csm_count + disc_count,
        "csm_outreach_count": csm_count,
        "discount_offer_count": disc_count,
        "total_spend_usd": round(spend, 2),
        "expected_gross_saved_arr_usd": round(exp_gross, 2),
        "expected_net_retained_arr_usd": round(exp_net, 2),
        "expected_roi_multiple": round(exp_roi, 2),
    }

    if include_realized and "churn_next_30d" in alloc_df.columns and alloc_df["churn_next_30d"].notna().all():
        y_true = alloc_df["churn_next_30d"].to_numpy(dtype=float)
        arr = alloc_df["arr_usd"].to_numpy(dtype=float)
        sens = (
            alloc_df["treatment_sensitivity"].to_numpy(dtype=float)
            if "treatment_sensitivity" in alloc_df.columns
            else np.ones(len(alloc_df), dtype=float)
        )
        eff_lift = np.where(
            alloc_df["action"] == "csm_outreach",
            np.clip(config.csm_save_lift * sens, 0.0, 0.85),
            np.where(
                alloc_df["action"] == "discount_offer",
                np.clip(config.discount_save_lift * sens, 0.0, 0.90),
                0.0,
            ),
        )
        realized_gross = float(np.sum(y_true * arr * eff_lift))
        realized_net = realized_gross - spend
        realized_roi = (realized_net / spend) if spend > 0 else 0.0
        summary["realized_gross_saved_arr_usd"] = round(realized_gross, 2)
        summary["realized_net_retained_arr_usd"] = round(realized_net, 2)
        summary["realized_roi_multiple"] = round(realized_roi, 2)

    return summary


def benchmark_retention_policies(
    df: pd.DataFrame,
    calibrated_prob: np.ndarray,
    heuristic_prob: np.ndarray,
    config: PolicyConfig,
    per_month: bool = True,
) -> dict[str, Any]:
    """Compare 4 retention policies under identical budget and CSM capacity constraints.

    When `per_month=True` and multiple `month_idx` values exist, applies the monthly
    budget and CSM cap independently to each snapshot month and aggregates totals.
    """
    work = df.copy().reset_index(drop=True)
    work["_cal_prob"] = np.clip(np.asarray(calibrated_prob, dtype=float), 0.0, 1.0)
    work["_heur_prob"] = np.clip(np.asarray(heuristic_prob, dtype=float), 0.0, 1.0)

    include_realized = "churn_next_30d" in work.columns and bool(work["churn_next_30d"].notna().all())

    if per_month and "month_idx" in work.columns and work["month_idx"].nunique() > 1:
        groups = [g.reset_index(drop=True) for _, g in work.groupby("month_idx", sort=True)]
    else:
        groups = [work]

    buckets: dict[str, list[pd.DataFrame]] = {
        "no_intervention": [],
        "heuristic_rules": [],
        "top_k_churn_risk": [],
        "expected_value_optimizer": [],
    }

    for grp in groups:
        cal_p = grp["_cal_prob"].to_numpy()
        heur_p = grp["_heur_prob"].to_numpy()
        base = grp.drop(columns=["_cal_prob", "_heur_prob"])

        buckets["no_intervention"].append(_apply_no_intervention(base, cal_p))
        buckets["heuristic_rules"].append(
            _apply_ranked_baseline_policy(
                base,
                ranking_score=heur_p,
                calibrated_prob=cal_p,
                config=config,
                min_score=config.heuristic_threshold,
            )
        )
        buckets["top_k_churn_risk"].append(
            _apply_ranked_baseline_policy(
                base,
                ranking_score=cal_p,
                calibrated_prob=cal_p,
                config=config,
                min_score=0.0,
            )
        )
        buckets["expected_value_optimizer"].append(
            optimize_retention_actions(base, cal_p, config)
        )

    policy_meta = [
        ("no_intervention", "No Intervention"),
        ("heuristic_rules", "Heuristic Rules"),
        ("top_k_churn_risk", "Top-K Churn Risk (Ignoring ARR)"),
        ("expected_value_optimizer", "Expected-Value MILP Optimizer"),
    ]

    policy_summaries: list[dict[str, Any]] = []
    combined_allocs: dict[str, pd.DataFrame] = {}
    for key, name in policy_meta:
        comb = pd.concat(buckets[key], ignore_index=True)
        combined_allocs[key] = comb
        policy_summaries.append(
            _summarize_allocation(
                comb,
                policy_key=key,
                policy_name=name,
                config=config,
                include_realized=include_realized,
            )
        )

    by_key = {p["policy_key"]: p for p in policy_summaries}
    ev_opt = by_key["expected_value_optimizer"]
    topk = by_key["top_k_churn_risk"]
    heur = by_key["heuristic_rules"]

    n_months = len(groups)
    total_at_risk_arr = float((work["arr_usd"].to_numpy(dtype=float) * work["_cal_prob"].to_numpy()).sum())

    incremental = {
        "expected_net_arr_vs_top_k_usd": round(
            ev_opt["expected_net_retained_arr_usd"] - topk["expected_net_retained_arr_usd"], 2
        ),
        "expected_net_arr_vs_heuristic_usd": round(
            ev_opt["expected_net_retained_arr_usd"] - heur["expected_net_retained_arr_usd"], 2
        ),
    }
    if include_realized:
        incremental["realized_net_arr_vs_top_k_usd"] = round(
            ev_opt["realized_net_retained_arr_usd"] - topk["realized_net_retained_arr_usd"], 2
        )
        incremental["realized_net_arr_vs_heuristic_usd"] = round(
            ev_opt["realized_net_retained_arr_usd"] - heur["realized_net_retained_arr_usd"], 2
        )

    return {
        "n_months": n_months,
        "monthly_budget_cap_usd": round(float(config.budget_usd), 2),
        "total_budget_cap_usd": round(float(config.budget_usd) * n_months, 2),
        "monthly_csm_capacity": int(config.max_csm_cases),
        "total_expected_at_risk_arr_usd": round(total_at_risk_arr, 2),
        "policy_config": config.to_dict(),
        "policies": policy_summaries,
        "incremental_lift": incremental,
        "optimal_allocation": combined_allocs["expected_value_optimizer"],
    }
