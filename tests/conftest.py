"""Shared pytest fixtures for SaaS Churn ROI tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from saas_churn_roi.api import create_app
from saas_churn_roi.artifacts import PipelineBundle, run_full_pipeline
from saas_churn_roi.data_gen import generate_saas_cohort
from saas_churn_roi.features import build_feature_mart
from saas_churn_roi.modeling import create_temporal_splits


@pytest.fixture(scope="session")
def raw_df():
    return generate_saas_cohort(n_accounts=1200, n_months=18, seed=42)


@pytest.fixture(scope="session")
def feature_df(raw_df):
    return build_feature_mart(raw_df)


@pytest.fixture(scope="session")
def splits(feature_df):
    return create_temporal_splits(feature_df)


@pytest.fixture(scope="session")
def bundle() -> PipelineBundle:
    # Use 200 bootstrap resamples in test suite for fast execution (~2-3s)
    return run_full_pipeline(n_accounts=1200, n_months=18, seed=42, n_bootstrap=200)


@pytest.fixture(scope="session")
def client(bundle: PipelineBundle) -> TestClient:
    app = create_app(bundle=bundle)
    return TestClient(app)
