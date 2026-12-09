"""Command-line interface for SaaS Churn ROI (`saas-churn-roi train`, `saas-churn-roi eval`, `saas-churn-roi serve`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from saas_churn_roi.artifacts import run_full_pipeline, save_bundle
from saas_churn_roi.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_EVAL_RESULTS_PATH


def _cmd_train(args: argparse.Namespace) -> None:
    bundle = run_full_pipeline(
        n_accounts=args.accounts,
        seed=args.seed,
        n_bootstrap=args.bootstrap_samples,
    )
    out_dir = save_bundle(bundle, Path(args.artifacts_dir))
    lgbm = bundle.eval_results["holdout_evaluation"]["models"]["lightgbm_calibrated"]["metrics"]
    rev = next(
        p
        for p in bundle.eval_results["roi_policy_benchmark"]["policies"]
        if p["policy_key"] == "expected_value_optimizer"
    )
    print(f"Saved trained artifacts to {out_dir}")
    print(
        f"Holdout LightGBM+Isotonic | ROC-AUC={lgbm['roc_auc']['point']:.4f} "
        f"| PR-AUC={lgbm['pr_auc']['point']:.4f} | Brier={lgbm['brier_score']['point']:.4f} "
        f"| ECE={lgbm['ece']['point']:.4f}"
    )
    print(
        f"Holdout MILP Optimizer | Expected Net ARR=${rev['expected_net_retained_arr_usd']:,.2f} "
        f"| Realized Net ARR=${rev['realized_net_retained_arr_usd']:,.2f} "
        f"| Spend=${rev['total_spend_usd']:,.2f}"
    )


def _cmd_eval(args: argparse.Namespace) -> None:
    bundle = run_full_pipeline(
        n_accounts=args.accounts,
        seed=args.seed,
        n_bootstrap=args.bootstrap_samples,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle.eval_results, indent=2), encoding="utf-8")
    if args.save_artifacts:
        save_bundle(bundle, Path(args.artifacts_dir))
    print(f"Wrote evaluation results to {output_path}")


def _cmd_serve(args: argparse.Namespace) -> None:
    uvicorn.run(
        "saas_churn_roi.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="saas-churn-roi",
        description="SaaS Churn ROI — Calibrated Retention & LTV Decision Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Generate data, train & calibrate models, save artifacts.")
    p_train.add_argument("--accounts", type=int, default=1200)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--bootstrap-samples", type=int, default=1000)
    p_train.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Run full reproducible evaluation harness.")
    p_eval.add_argument("--accounts", type=int, default=1200)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--bootstrap-samples", type=int, default=1000)
    p_eval.add_argument("--output", type=str, default=str(DEFAULT_EVAL_RESULTS_PATH))
    p_eval.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))
    p_eval.add_argument("--save-artifacts", action="store_true")
    p_eval.set_defaults(func=_cmd_eval)

    p_serve = sub.add_parser("serve", help="Start FastAPI service + Executive Dashboard UI.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
