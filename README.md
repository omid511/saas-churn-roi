# SaaS Churn ROI — Calibrated Retention & LTV Decision Engine

[![CI](https://github.com/omid511/saas-churn-roi/actions/workflows/ci.yml/badge.svg)](https://github.com/omid511/saas-churn-roi/actions/workflows/ci.yml)
[![CD](https://github.com/omid511/saas-churn-roi/actions/workflows/cd.yml/badge.svg)](https://github.com/omid511/saas-churn-roi/actions/workflows/cd.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**SaaS Churn ROI** is an end-to-end B2B SaaS churn risk and revenue retention decision engine. It transforms strictly point-in-time DuckDB SQL telemetry into temporally calibrated churn probabilities, plain-English TreeSHAP account risk drivers, and exact dollar-optimal retention actions (`none`, `csm_outreach`, `discount_offer`) via HiGHS MILP under monthly budget and CSM capacity limits.

---

## Demo

> *Demo walkthrough video / GIF coming soon — interactive budget & CSM capacity what-if sliders, real-time MILP Net Retained ARR policy comparison, filterable high-risk queue, and inline TreeSHAP account risk drivers.*

---

## Executive Problem Framing

Most B2B SaaS churn models fail to move Net Revenue Retention (NRR) for three operational reasons:

1. **Temporal & Feature Leakage:** Random k-fold splits across account-month panels leak future telemetry into training folds, inflating offline AUC while collapsing in production.
2. **Uncalibrated Probabilities:** Class-weighted gradient boosted trees rank high-risk accounts well, but their raw scores are not true probabilities — plugging them directly into Expected Value formulas leads to chronic overspending.
3. **Risk-First Targeting Ignores Unit Economics:** Sorting purely by churn probability (`Top-K Churn Risk`) consumes scarce CSM headcount on low-ARR SMB accounts while under-allocating to medium-high-risk Enterprise renewals worth 20x–30x more ARR.

**SaaS Churn ROI solves all three:**
- Computes **22 strictly backward-looking features** in an analytical **DuckDB SQL** feature mart (verified by a bit-for-bit future-perturbation zero-leakage test).
- Validates with **5-fold expanding-window temporal CV** and calibrates LightGBM on a strictly held-out temporal calibration fold (`months 11–12`) before out-of-time evaluation (`months 13–16`) with **1,000-resample 95% bootstrap CIs**.
- Solves a **Mixed-Integer Linear Program (HiGHS via `scipy.optimize.milp`)** to maximize **Expected Net Retained ARR** (`ARR * P(churn) * save_lift - action_cost`) subject to monthly budget and CSM capacity limits.

---

## System Architecture

```mermaid
flowchart LR
    A["Longitudinal SaaS Cohort<br/>(1,200 Accounts x 18 Months)<br/>15,299 Account-Month Rows"] --> B["DuckDB SQL Feature Mart<br/>(Strictly Backward Windows)<br/>22 Point-in-Time Features"]
    B --> C["Temporal Split Guard<br/>Train: Mo 3-10 | Cal: Mo 11-12<br/>Holdout: Mo 13-16 | Live: Mo 17"]
    C --> D["Weighted LightGBM<br/>+ Temporal Isotonic Calibration"]
    D --> E["TreeSHAP Explainer<br/>Plain-English Risk &<br/>Protective Drivers"]
    D --> F["MILP Retention ROI Optimizer<br/>Max Expected Net Retained ARR<br/>s.t. Budget & CSM Capacity"]
    E --> G["FastAPI Decision Service<br/>/api/score, /api/accounts,<br/>/api/simulate, /api/metrics"]
    F --> G
    G --> H["Executive What-If Dashboard<br/>Live Sliders + High-Risk Queue"]
```

---

## Measured Out-of-Time Benchmarks

All numbers below are reproduced directly from [`eval/results.json`](eval/results.json) (`seed=42`, 1,000 bootstrap resamples).

### Dataset & Strictly Temporal Partition

| Split | Snapshot Months | Rows | Observed 30d Churn Rate | Purpose |
| :--- | :---: | ---: | ---: | :--- |
| Warm-up History | `0 – 2` | 3,244 | — | Populates 90-day DuckDB lookback windows |
| **Train** | `3 – 10` | 7,607 | 4.88% | Base model fitting |
| **Calibration** | `11 – 12` | 1,474 | 7.26% | Strictly out-of-time isotonic calibration |
| **Out-of-Time Holdout** | `13 – 16` | 2,443 | 5.20% (127 events) | Final model & ROI policy evaluation |
| **Live Active Cohort** | `17` | 531 | Unobserved | Dashboard queue & interactive simulator (`$23.47M` ARR) |

*Cohort composition: 1,200 accounts (`686` SMB, `373` Mid-Market, `141` Enterprise), `15,299` raw account-month rows, `12,055` warmed feature-mart rows.*

### Holdout Model Performance (Months 13–16, 95% Bootstrap CIs)

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier Score (95% CI) | ECE (95% CI) | Top-Decile Lift (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Heuristic Risk Score | `0.8626` `[0.8246, 0.8968]` | `0.3710` `[0.2901, 0.4584]` | `0.0467` `[0.0419, 0.0517]` | `0.0767` `[0.0694, 0.0845]` | `5.89x` `[5.11x, 6.73x]` |
| Regularized Logistic Regression | `0.9204` `[0.8896, 0.9481]` | `0.6018` `[0.5187, 0.6848]` | `0.0302` `[0.0250, 0.0352]` | `0.0077` `[0.0063, 0.0161]` | `7.77x` `[7.08x, 8.41x]` |
| LightGBM (Uncalibrated, Weighted) | `0.9473` `[0.9265, 0.9659]` | `0.7083` `[0.6352, 0.7807]` | `0.0307` `[0.0261, 0.0352]` | `0.0304` `[0.0241, 0.0373]` | `7.62x` `[7.06x, 8.44x]` |
| **LightGBM + Isotonic Calibration** | **`0.9464`** `[0.9271, 0.9638]` | **`0.6719`** `[0.5979, 0.7483]` | **`0.0270`** `[0.0222, 0.0318]` | **`0.0139`** `[0.0092, 0.0209]` | **`7.62x`** `[7.11x, 8.43x]` |

*Key calibration takeaway:* Temporal isotonic calibration cuts LightGBM's **Expected Calibration Error (ECE) by 54%** (`0.0304 -> 0.0139`) and achieves the **lowest Brier Score (`0.0270`)** of all models while preserving top-tier nonlinear discrimination (`+0.0260` ROC-AUC and `+0.0701` PR-AUC over Logistic Regression).

*5-Fold Expanding-Window Temporal CV (val months 8–12):*
- **Heuristic Risk Score:** Mean ROC-AUC `0.8516 ± 0.0376` | Mean PR-AUC `0.4059`
- **Regularized Logistic Regression:** Mean ROC-AUC `0.9317 ± 0.0191` | Mean PR-AUC `0.6360`
- **LightGBM:** Mean ROC-AUC **`0.9515 ± 0.0136`** | Mean PR-AUC **`0.7094`**

---

### Holdout Retention ROI Policy Benchmark (Months 13–16)

All four policies operate under identical monthly constraints (`$22,000/mo` budget cap = `$88,000` over 4 holdout months; `28 CSM cases/mo`; CSM cost `$650` with `34%` save lift; Discount `12% ARR + $200` with `50%` save lift). **Realized Net Retained ARR** is evaluated strictly against observed holdout churn events (`y_true`) and account-level treatment sensitivity (never exposed to the ML models).

| Retention Policy | Accounts Targeted (CSM / Discount) | Total Spend | Expected Net Retained ARR | Expected Net ROI | Realized Net Retained ARR | Realized Net ROI |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| No Intervention | 0 (`0 / 0`) | `$0` | `$0` | `0.00x` | `$0` | `0.00x` |
| Heuristic Rules | 105 (`105 / 0`) | `$68,250` | `$366,642` | `5.37x` | `$269,077` | `3.94x` |
| Top-K Churn Risk (Ignoring ARR) | 121 (`112 / 9`) | `$86,682` | `$965,931` | `11.14x` | `$827,838` | `9.55x` |
| **Expected-Value MILP Optimizer** | **125 (`112 / 13`)** | **`$87,327`** | **`$1,216,168`** | **`13.93x`** | **`$998,851`** | **`11.44x`** |

**Incremental Business Impact (Same Budget & CSM Capacity):**
- **vs. Top-K Churn Risk (Ignoring ARR):** `+$250,237` Expected Net Retained ARR (**`+$171,013` / +20.7% Realized Net Retained ARR**)
- **vs. Heuristic Rules:** `+$849,527` Expected Net Retained ARR (**`+$729,774` / +271.2% Realized Net Retained ARR**)

---

## Methodology & Leakage Prevention

1. **Zero-Leakage DuckDB SQL Feature Mart (`src/saas_churn_roi/features.py`):**
   - Every rolling metric uses strictly backward SQL window clauses (`LAG(..., 1/2/3)` and `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` / `ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING`) partitioned by `account_id` and ordered by `month_idx ASC`.
   - `tests/test_data_and_features.py::test_zero_future_leakage_strict_perturbation` mutates every feature and label strictly after cutoff month `T=10` (e.g., 75x usage, 99 billing failures, 999 tickets) and asserts bit-for-bit equality (`check_exact=True`) for all feature rows `<= T`.
2. **Per-Account TreeSHAP Explanations (`src/saas_churn_roi/explain.py`):**
   - Exact TreeSHAP log-odds attributions are translated into plain-English business labels (e.g., `"Usage dropped 38% over 60d"`, `"2 billing failures in last 90d"`, `"Contract renewal in 1 month"`, `"Strong seat utilization (91% of licensed seats)"`).
3. **Exact Budget- & Capacity-Constrained MILP (`src/saas_churn_roi/optimizer.py`):**
   - Solves a multiple-choice knapsack with coupled budget and CSM headcount constraints using HiGHS (`scipy.optimize.milp`) in `<50ms` per cohort, guaranteeing zero negative-EV interventions and exact global optimality.

---

## Quickstart

### 1. Local Setup (Python 3.12 + `uv`)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. CLI Commands (`train`, `eval`, `serve`)

```bash
# Train models, calibrate temporally, and save serving artifacts to artifacts/
.venv/bin/saas-churn-roi train

# Run the full reproducible evaluation harness -> eval/results.json
.venv/bin/python eval/run_eval.py

# Launch FastAPI service + Executive What-If Dashboard at http://127.0.0.1:8000
.venv/bin/saas-churn-roi serve --host 127.0.0.1 --port 8000
```

### 3. API Endpoints

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | Self-contained Executive What-If Retention Dashboard UI |
| `GET /health` | Service readiness, live account count, holdout ROC-AUC & ECE |
| `GET /api/metrics` | Full model comparison (95% CIs), temporal CV, and 4-policy ROI benchmark |
| `GET /api/accounts` | Filterable (`segment`, `risk_tier`, `sort_by`, `limit`) account queue with inline TreeSHAP drivers |
| `POST /api/score` | Real-time single-account calibrated risk scoring, TreeSHAP explanation, and optimal action |
| `POST /api/simulate` | Interactive budget, CSM capacity, discount rate, and save-lift what-if ROI simulation |

Example real-time scoring request:

```bash
curl -s -X POST http://127.0.0.1:8000/api/score \
  -H "Content-Type: application/json" \
  -d '{
    "company_name": "Meridian Systems",
    "segment": "Enterprise",
    "arr_usd": 185000,
    "seat_utilization_ratio": 0.34,
    "usage_delta_60d": -0.41,
    "billing_failures_90d": 2,
    "sla_breaches_90d": 3,
    "exec_sponsor_change_90d": 1,
    "nps_score": -20,
    "months_to_renewal": 1
  }' | python -m json.tool
```

---

## Docker

Pull the published container image directly from GitHub Container Registry:

```bash
docker pull ghcr.io/omid511/saas-churn-roi:latest
docker run --rm -p 8000:8000 ghcr.io/omid511/saas-churn-roi:latest
```

Or build locally:

```bash
docker build -t saas-churn-roi .
docker run --rm -p 8000:8000 saas-churn-roi
```

---

## Verification & Quality Gates

```bash
.venv/bin/ruff check src tests eval
.venv/bin/pytest -q
.venv/bin/python eval/run_eval.py
```

---

## Project Structure

```text
saas-churn-roi/
├── .github/workflows/
│   ├── ci.yml                      # Ruff + Pytest + eval smoke + Docker build check
│   └── cd.yml                      # GHCR image publish + tag-triggered GitHub Releases
├── Dockerfile                      # Lightweight Python 3.12 CPU container
├── LICENSE                         # MIT License
├── pyproject.toml                  # Dependencies, ruff/pytest config, `saas-churn-roi` CLI
├── eval/
│   ├── run_eval.py                 # Reproducible end-to-end benchmark runner
│   └── results.json                # Exact measured metrics & ROI tables (seed=42)
├── src/saas_churn_roi/
│   ├── config.py                   # Temporal split bounds, feature specs, policy defaults
│   ├── data_gen.py                 # Deterministic longitudinal B2B SaaS cohort generator
│   ├── features.py                 # DuckDB SQL point-in-time feature mart
│   ├── modeling.py                 # Expanding-window CV, 3 models, calibration, bootstrap CIs
│   ├── explain.py                  # TreeSHAP per-account plain-English business drivers
│   ├── optimizer.py                # HiGHS MILP budget/CSM optimizer + 4-policy benchmark
│   ├── artifacts.py                # Pipeline orchestration & artifact persistence
│   ├── api.py                      # FastAPI service (/health, /api/*, dashboard)
│   ├── cli.py                      # CLI entrypoints (`saas-churn-roi train|eval|serve`)
│   └── static/index.html           # Zero-build Executive What-If Dashboard UI
└── tests/                          # 21 unit & integration tests (zero-leakage, CV, SHAP, MILP, API)
```
