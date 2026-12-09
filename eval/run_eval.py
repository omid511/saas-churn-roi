"""Reproducible end-to-end evaluation harness for SaaS Churn ROI.

Executes:
  1. Deterministic synthetic B2B SaaS cohort generation (seed=42)
  2. Analytical DuckDB point-in-time feature mart
  3. Expanding-window temporal cross-validation
  4. Temporal train / calibration / out-of-time holdout evaluation with 95% bootstrap CIs
  5. 4-policy budget- & CSM-capacity-constrained Retention ROI benchmark
  6. Persists full machine-readable results to eval/results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from saas_churn_roi.artifacts import run_full_pipeline, save_bundle
from saas_churn_roi.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_EVAL_RESULTS_PATH


def _fmt_ci(stat: dict[str, float]) -> str:
    return f"{stat['point']:.4f} [{stat['ci_low']:.4f}, {stat['ci_high']:.4f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SaaS Churn ROI full evaluation harness.")
    parser.add_argument("--accounts", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--output", type=str, default=str(DEFAULT_EVAL_RESULTS_PATH))
    parser.add_argument("--save-artifacts", action="store_true")
    args = parser.parse_args()

    bundle = run_full_pipeline(
        n_accounts=args.accounts,
        seed=args.seed,
        n_bootstrap=args.bootstrap_samples,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle.eval_results, indent=2), encoding="utf-8")

    if args.save_artifacts:
        save_bundle(bundle, DEFAULT_ARTIFACTS_DIR)

    ds = bundle.eval_results["dataset"]
    ev = bundle.eval_results["holdout_evaluation"]
    roi = bundle.eval_results["roi_policy_benchmark"]

    print("=" * 88)
    print("SaaS Churn ROI — Reproducible Temporal Evaluation Summary")
    print("=" * 88)
    print(
        f"Accounts: {ds['n_accounts']} | Months: {ds['n_months']} | "
        f"Raw rows: {ds['raw_account_month_rows']:,} | Feature mart rows: {ds['feature_mart_rows']:,}"
    )
    print(
        f"Holdout (months {ds['splits']['test_months']}): "
        f"{ev['holdout_rows']:,} rows, {ev['holdout_churn_events']} churns "
        f"({ev['holdout_churn_rate'] * 100:.2f}%)"
    )
    print("-" * 88)
    print(f"{'Model':<34} {'ROC-AUC (95% CI)':<26} {'PR-AUC':<10} {'Brier':<9} {'ECE':<9} {'Lift@10%'}")
    for key in ("heuristic", "logistic_regression", "lightgbm_uncalibrated", "lightgbm_calibrated"):
        entry = ev["models"][key]
        m = entry["metrics"]
        print(
            f"{entry['display_name']:<34} "
            f"{_fmt_ci(m['roc_auc']):<26} "
            f"{m['pr_auc']['point']:<10.4f} "
            f"{m['brier_score']['point']:<9.4f} "
            f"{m['ece']['point']:<9.4f} "
            f"{m['top_decile_lift']['point']:.2f}x"
        )
    print("-" * 88)
    print(
        f"Holdout Retention ROI ({roi['n_months']} months | "
        f"Budget Cap=${roi['total_budget_cap_usd']:,.0f} | CSM Cap={roi['monthly_csm_capacity']}/mo)"
    )
    print(
        f"{'Policy':<36} {'Targets':<8} {'Spend ($)':<12} {'Exp Net ARR':<14} "
        f"{'Realized Net ARR':<17} {'Realized ROI'}"
    )
    for p in roi["policies"]:
        print(
            f"{p['policy_name']:<36} "
            f"{p['accounts_targeted']:<8} "
            f"${p['total_spend_usd']:<11,.0f} "
            f"${p['expected_net_retained_arr_usd']:<13,.0f} "
            f"${p['realized_net_retained_arr_usd']:<16,.0f} "
            f"{p['realized_roi_multiple']:.2f}x"
        )
    print("=" * 88)
    print(f"Saved JSON results -> {output_path}")


if __name__ == "__main__":
    main()
