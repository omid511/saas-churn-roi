"""End-to-end training pipeline orchestration and lightweight artifact persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from saas_churn_roi.config import (
    DEFAULT_ARTIFACTS_DIR,
    FEATURE_COLUMNS,
    PolicyConfig,
)
from saas_churn_roi.data_gen import generate_saas_cohort
from saas_churn_roi.explain import ChurnExplainer
from saas_churn_roi.features import build_feature_mart
from saas_churn_roi.modeling import (
    TrainedSuite,
    create_temporal_splits,
    evaluate_model_suite,
    run_expanding_window_cv,
    train_model_suite,
)
from saas_churn_roi.optimizer import benchmark_retention_policies, optimize_retention_actions


def assign_risk_tier(prob: float) -> str:
    """Map calibrated 30-day churn probability to an executive risk tier."""
    if prob >= 0.35:
        return "Critical"
    if prob >= 0.18:
        return "High"
    if prob >= 0.08:
        return "Medium"
    return "Low"


@dataclass
class PipelineBundle:
    """In-memory serving and evaluation bundle."""

    suite: TrainedSuite
    explainer: ChurnExplainer
    live_scored_df: pd.DataFrame
    live_explanations: dict[str, dict[str, Any]]
    eval_results: dict[str, Any]
    policy_config: PolicyConfig


def run_full_pipeline(
    n_accounts: int = 1200,
    n_months: int = 18,
    seed: int = 42,
    n_bootstrap: int = 1000,
    policy_config: PolicyConfig | None = None,
) -> PipelineBundle:
    """Run data generation -> DuckDB feature mart -> temporal CV -> calibration -> ROI benchmark."""
    cfg = policy_config or PolicyConfig()

    raw_df = generate_saas_cohort(n_accounts=n_accounts, n_months=n_months, seed=seed)
    feature_df = build_feature_mart(raw_df)
    splits = create_temporal_splits(feature_df)

    cv_results = run_expanding_window_cv(feature_df, seed=seed)
    suite = train_model_suite(splits, calibration_method="isotonic", seed=seed)
    model_eval, holdout_preds = evaluate_model_suite(
        suite, splits, n_bootstrap=n_bootstrap, seed=seed
    )

    roi_benchmark = benchmark_retention_policies(
        splits.test_df,
        calibrated_prob=holdout_preds["lightgbm_calibrated"],
        heuristic_prob=holdout_preds["heuristic"],
        config=cfg,
        per_month=True,
    )
    # Strip DataFrame before JSON serialization
    roi_summary = {k: v for k, v in roi_benchmark.items() if k != "optimal_allocation"}

    # Score live active snapshot cohort (month 17) with calibrated model + TreeSHAP
    live_df = splits.live_df.copy().reset_index(drop=True)
    X_live = live_df[FEATURE_COLUMNS]
    live_cal_prob = suite.lgbm_calibrated_model.predict_proba(X_live)[:, 1]
    live_heur_prob = suite.heuristic_model.predict_proba(X_live)[:, 1]

    live_opt = optimize_retention_actions(live_df, live_cal_prob, cfg)
    live_opt["heuristic_prob"] = live_heur_prob
    live_opt["risk_tier"] = [assign_risk_tier(float(p)) for p in live_cal_prob]

    explainer = ChurnExplainer(suite.lgbm_raw_model, feature_columns=FEATURE_COLUMNS)
    batch_expl = explainer.explain_batch(X_live, top_k_risk=3, top_k_protective=2)
    live_explanations = {
        str(live_opt.loc[i, "account_id"]): batch_expl[i] for i in range(len(live_opt))
    }

    # Segment summary on raw dataset
    seg_counts = raw_df.groupby("segment")["account_id"].nunique().to_dict()
    dataset_summary = {
        "n_accounts": int(raw_df["account_id"].nunique()),
        "n_months": int(raw_df["month_idx"].nunique()),
        "raw_account_month_rows": int(len(raw_df)),
        "feature_mart_rows": int(len(feature_df)),
        "feature_count": len(FEATURE_COLUMNS),
        "segments": {str(k): int(v) for k, v in seg_counts.items()},
        "splits": splits.summary,
        "live_cohort_total_arr_usd": round(float(live_opt["arr_usd"].sum()), 2),
        "live_cohort_expected_at_risk_arr_usd": round(
            float(live_opt["expected_at_risk_arr_usd"].sum()), 2
        ),
    }

    eval_results: dict[str, Any] = {
        "project": "SaaS Churn ROI — Calibrated Retention & LTV Decision Engine",
        "version": "0.1.0",
        "seed": int(seed),
        "dataset": dataset_summary,
        "expanding_window_cv": cv_results,
        "holdout_evaluation": model_eval,
        "roi_policy_benchmark": roi_summary,
    }

    return PipelineBundle(
        suite=suite,
        explainer=explainer,
        live_scored_df=live_opt,
        live_explanations=live_explanations,
        eval_results=eval_results,
        policy_config=cfg,
    )


def save_bundle(bundle: PipelineBundle, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> Path:
    """Persist trained models, scored live snapshot, and evaluation results."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "suite": bundle.suite,
        "live_scored_df": bundle.live_scored_df,
        "live_explanations": bundle.live_explanations,
        "policy_config": bundle.policy_config,
    }
    joblib.dump(payload, artifacts_dir / "bundle.joblib", compress=3)
    (artifacts_dir / "eval_results.json").write_text(
        json.dumps(bundle.eval_results, indent=2), encoding="utf-8"
    )
    return artifacts_dir


def load_bundle(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> PipelineBundle:
    """Load persisted bundle from disk."""
    artifacts_dir = Path(artifacts_dir)
    payload = joblib.load(artifacts_dir / "bundle.joblib")
    eval_results = json.loads((artifacts_dir / "eval_results.json").read_text(encoding="utf-8"))
    suite: TrainedSuite = payload["suite"]
    explainer = ChurnExplainer(suite.lgbm_raw_model, feature_columns=suite.feature_columns)
    return PipelineBundle(
        suite=suite,
        explainer=explainer,
        live_scored_df=payload["live_scored_df"],
        live_explanations=payload["live_explanations"],
        eval_results=eval_results,
        policy_config=payload["policy_config"],
    )


def load_or_build_bundle(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    n_bootstrap: int = 400,
) -> PipelineBundle:
    """Load cached bundle if available, otherwise run pipeline and persist."""
    artifacts_dir = Path(artifacts_dir)
    if (artifacts_dir / "bundle.joblib").exists() and (artifacts_dir / "eval_results.json").exists():
        return load_bundle(artifacts_dir)
    bundle = run_full_pipeline(n_bootstrap=n_bootstrap)
    save_bundle(bundle, artifacts_dir)
    return bundle


def score_single_account_features(
    bundle: PipelineBundle,
    features_row: dict[str, float],
    arr_usd: float,
    config: PolicyConfig | None = None,
) -> dict[str, Any]:
    """Score a single feature dict with calibrated probability, TreeSHAP, and optimal action."""
    from saas_churn_roi.optimizer import recommend_single_account_action

    cfg = config or bundle.policy_config
    row_df = pd.DataFrame([{col: float(features_row[col]) for col in FEATURE_COLUMNS}])
    cal_prob = float(bundle.suite.lgbm_calibrated_model.predict_proba(row_df)[0, 1])
    raw_prob = float(bundle.suite.lgbm_raw_model.predict_proba(row_df)[0, 1])
    heur_prob = float(bundle.suite.heuristic_model.predict_proba(row_df)[0, 1])
    expl = bundle.explainer.explain_one(row_df, top_k_risk=4, top_k_protective=3)
    rec = recommend_single_account_action(arr_usd=arr_usd, churn_prob=cal_prob, config=cfg)

    return {
        "calibrated_churn_prob": round(cal_prob, 4),
        "uncalibrated_churn_prob": round(raw_prob, 4),
        "heuristic_risk_score": round(heur_prob, 4),
        "risk_tier": assign_risk_tier(cal_prob),
        "arr_usd": round(float(arr_usd), 2),
        "expected_at_risk_arr_usd": round(float(arr_usd) * cal_prob, 2),
        **rec,
        "explanation": expl,
    }


def extract_live_probs(bundle: PipelineBundle) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated and heuristic probability arrays for the live scoring cohort."""
    cal_p = bundle.live_scored_df["churn_prob"].to_numpy(dtype=float)
    heur_p = bundle.live_scored_df["heuristic_prob"].to_numpy(dtype=float)
    return cal_p, heur_p
