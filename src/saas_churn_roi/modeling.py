"""Leak-free temporal splitting, expanding-window CV, modeling, calibration, and bootstrap CIs."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from saas_churn_roi.config import (
    CAL_MAX_MONTH,
    CAL_MIN_MONTH,
    FEATURE_COLUMNS,
    LIVE_SNAPSHOT_MONTH,
    TARGET_COL,
    TEST_MAX_MONTH,
    TEST_MIN_MONTH,
    TRAIN_MAX_MONTH,
)


@dataclass
class TemporalSplits:
    """Strictly time-ordered dataset splits with zero temporal overlap."""

    train_df: pd.DataFrame
    cal_df: pd.DataFrame
    test_df: pd.DataFrame
    live_df: pd.DataFrame

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "train_rows": int(len(self.train_df)),
            "train_months": sorted(int(m) for m in self.train_df["month_idx"].unique()),
            "train_churn_rate": round(float(self.train_df[TARGET_COL].mean()), 4),
            "cal_rows": int(len(self.cal_df)),
            "cal_months": sorted(int(m) for m in self.cal_df["month_idx"].unique()),
            "cal_churn_rate": round(float(self.cal_df[TARGET_COL].mean()), 4),
            "test_rows": int(len(self.test_df)),
            "test_months": sorted(int(m) for m in self.test_df["month_idx"].unique()),
            "test_churn_rate": round(float(self.test_df[TARGET_COL].mean()), 4),
            "live_rows": int(len(self.live_df)),
            "live_month": int(self.live_df["month_idx"].iloc[0]) if len(self.live_df) else None,
        }


def create_temporal_splits(
    feature_df: pd.DataFrame,
    train_max_month: int = TRAIN_MAX_MONTH,
    cal_min_month: int = CAL_MIN_MONTH,
    cal_max_month: int = CAL_MAX_MONTH,
    test_min_month: int = TEST_MIN_MONTH,
    test_max_month: int = TEST_MAX_MONTH,
    live_month: int = LIVE_SNAPSHOT_MONTH,
) -> TemporalSplits:
    """Partition the feature mart into strictly non-overlapping temporal slices."""
    if not (train_max_month < cal_min_month <= cal_max_month < test_min_month <= test_max_month):
        raise ValueError("Temporal split boundaries must be strictly increasing.")

    labeled = feature_df[feature_df[TARGET_COL].notna()].copy()
    labeled[TARGET_COL] = labeled[TARGET_COL].astype(int)

    train_df = labeled[labeled["month_idx"] <= train_max_month].reset_index(drop=True)
    cal_df = labeled[
        (labeled["month_idx"] >= cal_min_month) & (labeled["month_idx"] <= cal_max_month)
    ].reset_index(drop=True)
    test_df = labeled[
        (labeled["month_idx"] >= test_min_month) & (labeled["month_idx"] <= test_max_month)
    ].reset_index(drop=True)
    live_df = feature_df[feature_df["month_idx"] == live_month].reset_index(drop=True)

    if train_df.empty or cal_df.empty or test_df.empty:
        raise ValueError("One or more temporal splits are empty.")

    assert int(train_df["month_idx"].max()) < int(cal_df["month_idx"].min())
    assert int(cal_df["month_idx"].max()) < int(test_df["month_idx"].min())
    if not live_df.empty:
        assert int(test_df["month_idx"].max()) < int(live_df["month_idx"].min())

    return TemporalSplits(
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        live_df=live_df,
    )


class HeuristicRiskModel:
    """Simple ops rule baseline combining usage drop, billing failures, and support ticket spikes."""

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> HeuristicRiskModel:
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        usage_drop = np.clip(-X["usage_delta_60d"].to_numpy(dtype=float), 0.0, 0.95)
        billing = np.clip(X["billing_failures_90d"].to_numpy(dtype=float), 0.0, 3.0)
        ticket_spike = np.clip(X["ticket_spike_velocity"].to_numpy(dtype=float) - 1.4, 0.0, 3.5)
        tickets_hi = (X["tickets_30d"].to_numpy(dtype=float) >= 5.0).astype(float)

        # Typical RevOps scorecard rule: usage contraction + billing failures + ticket surge
        score = (
            -3.05
            + 2.40 * usage_drop
            + 0.85 * billing
            + 0.45 * ticket_spike
            + 0.40 * tickets_hi
        )
        prob_pos = 1.0 / (1.0 + np.exp(-np.clip(score, -15.0, 15.0)))
        return np.column_stack([1.0 - prob_pos, prob_pos])


def _build_logistic_model(seed: int = 42) -> Pipeline:
    sig = inspect.signature(LogisticRegression.__init__)
    if "alpha" in sig.parameters:
        clf = LogisticRegression(alpha=2.5, max_iter=1000, random_state=seed)
    else:
        clf = LogisticRegression(C=0.4, max_iter=1000, random_state=seed)
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def _build_lgbm_model(seed: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=190,
        learning_rate=0.04,
        num_leaves=19,
        max_depth=5,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=3.0,
        scale_pos_weight=4.0,
        random_state=seed,
        n_jobs=2,
        verbose=-1,
    )


def _calibrate_prefit_classifier(
    base_estimator: Any,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    method: str = "sigmoid",
) -> CalibratedClassifierCV:
    """Calibrate a pre-fitted estimator on a strictly held-out temporal fold."""
    try:
        from sklearn.frozen import FrozenEstimator

        calibrator = CalibratedClassifierCV(FrozenEstimator(base_estimator), method=method)
    except ImportError:
        calibrator = CalibratedClassifierCV(base_estimator, method=method, cv="prefit")
    calibrator.fit(X_cal, y_cal)
    return calibrator


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_top_decile_lift(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Churn capture lift in the top 10% highest-risk predicted accounts."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    base_rate = float(y_true.mean())
    if base_rate <= 0.0 or len(y_true) == 0:
        return 0.0
    k = max(1, int(np.ceil(0.10 * len(y_true))))
    top_idx = np.argsort(-y_prob)[:k]
    top_rate = float(y_true[top_idx].mean())
    return float(top_rate / base_rate)


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, Brier Score, ECE, and Top-Decile Lift."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob, n_bins=10),
        "top_decile_lift": compute_top_decile_lift(y_true, y_prob),
    }


def bootstrap_metrics_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute point estimates and percentile bootstrap confidence intervals."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    point = compute_classification_metrics(y_true, y_prob)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        # Skip degenerate single-class draws
        if yt.min() == yt.max():
            continue
        yp = y_prob[idx]
        m = compute_classification_metrics(yt, yp)
        for k, v in m.items():
            samples[k].append(v)

    alpha = (1.0 - ci) / 2.0
    out: dict[str, dict[str, float]] = {}
    for k, point_val in point.items():
        arr = np.asarray(samples[k], dtype=float)
        lo = float(np.quantile(arr, alpha)) if len(arr) else point_val
        hi = float(np.quantile(arr, 1.0 - alpha)) if len(arr) else point_val
        out[k] = {
            "point": round(point_val, 4),
            "ci_low": round(lo, 4),
            "ci_high": round(hi, 4),
        }
    return out


def run_expanding_window_cv(
    feature_df: pd.DataFrame,
    min_train_end: int = 7,
    max_val_month: int = CAL_MAX_MONTH,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strictly expanding-window temporal cross-validation across development months."""
    labeled = feature_df[feature_df[TARGET_COL].notna()].copy()
    labeled[TARGET_COL] = labeled[TARGET_COL].astype(int)

    folds: list[dict[str, Any]] = []
    for train_end in range(min_train_end, max_val_month):
        val_month = train_end + 1
        tr = labeled[labeled["month_idx"] <= train_end]
        va = labeled[labeled["month_idx"] == val_month]
        if tr.empty or va.empty or va[TARGET_COL].nunique() < 2:
            continue

        X_tr, y_tr = tr[FEATURE_COLUMNS], tr[TARGET_COL].to_numpy()
        X_va, y_va = va[FEATURE_COLUMNS], va[TARGET_COL].to_numpy()

        heuristic = HeuristicRiskModel().fit(X_tr, y_tr)
        lr = _build_logistic_model(seed=seed).fit(X_tr, y_tr)
        lgbm = _build_lgbm_model(seed=seed).fit(X_tr, y_tr)

        folds.append(
            {
                "train_max_month": int(train_end),
                "val_month": int(val_month),
                "train_rows": int(len(tr)),
                "val_rows": int(len(va)),
                "heuristic": {
                    k: round(v, 4)
                    for k, v in compute_classification_metrics(
                        y_va, heuristic.predict_proba(X_va)[:, 1]
                    ).items()
                },
                "logistic_regression": {
                    k: round(v, 4)
                    for k, v in compute_classification_metrics(
                        y_va, lr.predict_proba(X_va)[:, 1]
                    ).items()
                },
                "lightgbm": {
                    k: round(v, 4)
                    for k, v in compute_classification_metrics(
                        y_va, lgbm.predict_proba(X_va)[:, 1]
                    ).items()
                },
            }
        )

    summary: dict[str, dict[str, float]] = {}
    for model_key in ("heuristic", "logistic_regression", "lightgbm"):
        roc_vals = [f[model_key]["roc_auc"] for f in folds]
        pr_vals = [f[model_key]["pr_auc"] for f in folds]
        brier_vals = [f[model_key]["brier_score"] for f in folds]
        ece_vals = [f[model_key]["ece"] for f in folds]
        summary[model_key] = {
            "mean_roc_auc": round(float(np.mean(roc_vals)), 4),
            "std_roc_auc": round(float(np.std(roc_vals)), 4),
            "mean_pr_auc": round(float(np.mean(pr_vals)), 4),
            "std_pr_auc": round(float(np.std(pr_vals)), 4),
            "mean_brier_score": round(float(np.mean(brier_vals)), 4),
            "mean_ece": round(float(np.mean(ece_vals)), 4),
        }

    return {"n_folds": len(folds), "folds": folds, "summary": summary}


@dataclass
class TrainedSuite:
    """Trained baseline and production models plus temporal calibration diagnostics."""

    heuristic_model: HeuristicRiskModel
    logistic_model: Pipeline
    lgbm_raw_model: LGBMClassifier
    lgbm_calibrated_model: CalibratedClassifierCV
    calibration_method: str
    feature_columns: list[str]


def train_model_suite(
    splits: TemporalSplits,
    calibration_method: str = "isotonic",
    seed: int = 42,
) -> TrainedSuite:
    """Train Heuristic, Regularized Logistic Regression, and Temporally Calibrated LightGBM."""
    X_train = splits.train_df[FEATURE_COLUMNS]
    y_train = splits.train_df[TARGET_COL].to_numpy(dtype=int)

    X_cal = splits.cal_df[FEATURE_COLUMNS]
    y_cal = splits.cal_df[TARGET_COL].to_numpy(dtype=int)

    # Fit heuristic (stateless rules)
    heuristic = HeuristicRiskModel().fit(X_train, y_train)

    # Fit regularized logistic regression on train + cal for a strong linear benchmark
    X_train_cal = pd.concat([X_train, X_cal], ignore_index=True)
    y_train_cal = np.concatenate([y_train, y_cal])
    logistic = _build_logistic_model(seed=seed).fit(X_train_cal, y_train_cal)

    # Fit LightGBM strictly on train, then calibrate strictly on temporal calibration fold
    lgbm_raw = _build_lgbm_model(seed=seed).fit(X_train, y_train)
    lgbm_cal = _calibrate_prefit_classifier(
        lgbm_raw, X_cal, y_cal, method=calibration_method
    )

    return TrainedSuite(
        heuristic_model=heuristic,
        logistic_model=logistic,
        lgbm_raw_model=lgbm_raw,
        lgbm_calibrated_model=lgbm_cal,
        calibration_method=calibration_method,
        feature_columns=list(FEATURE_COLUMNS),
    )


def evaluate_model_suite(
    suite: TrainedSuite,
    splits: TemporalSplits,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate all models on the exact same out-of-time holdout with 95% bootstrap CIs."""
    X_test = splits.test_df[FEATURE_COLUMNS]
    y_test = splits.test_df[TARGET_COL].to_numpy(dtype=int)

    preds: dict[str, np.ndarray] = {
        "heuristic": suite.heuristic_model.predict_proba(X_test)[:, 1],
        "logistic_regression": suite.logistic_model.predict_proba(X_test)[:, 1],
        "lightgbm_uncalibrated": suite.lgbm_raw_model.predict_proba(X_test)[:, 1],
        "lightgbm_calibrated": suite.lgbm_calibrated_model.predict_proba(X_test)[:, 1],
    }

    display_names = {
        "heuristic": "Heuristic Risk Score",
        "logistic_regression": "Regularized Logistic Regression",
        "lightgbm_uncalibrated": "LightGBM (Uncalibrated, Weighted)",
        "lightgbm_calibrated": "LightGBM + Isotonic Calibration",
    }

    metrics_by_model: dict[str, Any] = {}
    for key, prob in preds.items():
        metrics_by_model[key] = {
            "display_name": display_names[key],
            "metrics": bootstrap_metrics_ci(
                y_test, prob, n_bootstrap=n_bootstrap, ci=0.95, seed=seed
            ),
        }

    # Reliability curve (10 bins) for the calibrated production model
    y_prob = preds["lightgbm_calibrated"]
    bin_edges = np.linspace(0.0, 1.0, 11)
    reliability_bins: list[dict[str, Any]] = []
    for i in range(10):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        mask = (y_prob >= lo) & (y_prob <= hi if i == 9 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            reliability_bins.append(
                {
                    "bin_range": f"{lo:.1f}-{hi:.1f}",
                    "count": cnt,
                    "mean_predicted": round(float(y_prob[mask].mean()), 4),
                    "observed_rate": round(float(y_test[mask].mean()), 4),
                }
            )

    evaluation = {
        "holdout_rows": int(len(y_test)),
        "holdout_churn_events": int(y_test.sum()),
        "holdout_churn_rate": round(float(y_test.mean()), 4),
        "bootstrap_resamples": int(n_bootstrap),
        "calibration_method": suite.calibration_method,
        "models": metrics_by_model,
        "reliability_bins": reliability_bins,
    }
    return evaluation, preds
