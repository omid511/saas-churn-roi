"""Deterministic longitudinal B2B SaaS cohort generator.

Generates realistic multi-month account snapshots with ARR tiers (SMB / Mid-Market /
Enterprise), product usage trajectories, seat utilization, NPS/CSAT, support ticket
spikes, SLA breaches, billing failures, executive sponsor turnover, contract renewal
cycles, and nonlinear churn hazards.

All observable features at snapshot month t depend strictly on state at <= t.
The binary target `churn_next_30d` reflects whether an account cancels before month t+1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

_COMPANY_PREFIXES = (
    "Apex",
    "Northstar",
    "Vanguard",
    "Helios",
    "Meridian",
    "Stratos",
    "Cobalt",
    "Lumen",
    "Vertex",
    "Redwood",
    "Pinnacle",
    "Catalyst",
    "Kestrel",
    "Aegis",
    "Boreal",
    "Solstice",
    "Foundry",
    "Summit",
    "Atlas",
    "Horizon",
    "Vector",
    "Beacon",
    "Harbor",
    "Crest",
    "Prism",
    "Quarry",
    "Pulse",
    "Silverline",
    "Granite",
    "Cinder",
)

_COMPANY_SUFFIXES = (
    "Systems",
    "Analytics",
    "Cloud",
    "Logistics",
    "Health",
    "Bio",
    "FinTech",
    "Robotics",
    "Networks",
    "Data",
    "Labs",
    "Works",
    "Dynamics",
    "Security",
    "Industries",
    "Commerce",
    "Digital",
    "Software",
    "Capital",
    "Partners",
)


@dataclass(frozen=True)
class SegmentSpec:
    name: str
    share: float
    arr_log_mean: float
    arr_log_std: float
    arr_min: float
    arr_max: float
    seats_per_10k_arr: float
    base_sessions_per_seat: float
    base_tickets: float
    billing_fail_rate: float
    base_churn_logit: float


_SEGMENT_SPECS: tuple[SegmentSpec, ...] = (
    SegmentSpec(
        name="SMB",
        share=0.58,
        arr_log_mean=math.log(9_500.0),
        arr_log_std=0.42,
        arr_min=3_600.0,
        arr_max=20_000.0,
        seats_per_10k_arr=13.0,
        base_sessions_per_seat=14.0,
        base_tickets=1.2,
        billing_fail_rate=0.055,
        base_churn_logit=-6.05,
    ),
    SegmentSpec(
        name="Mid-Market",
        share=0.30,
        arr_log_mean=math.log(44_000.0),
        arr_log_std=0.38,
        arr_min=20_500.0,
        arr_max=92_000.0,
        seats_per_10k_arr=11.0,
        base_sessions_per_seat=17.0,
        base_tickets=2.6,
        billing_fail_rate=0.032,
        base_churn_logit=-6.30,
    ),
    SegmentSpec(
        name="Enterprise",
        share=0.12,
        arr_log_mean=math.log(168_000.0),
        arr_log_std=0.36,
        arr_min=95_000.0,
        arr_max=340_000.0,
        seats_per_10k_arr=9.5,
        base_sessions_per_seat=20.0,
        base_tickets=4.8,
        billing_fail_rate=0.020,
        base_churn_logit=-6.55,
    ),
)

_SPEC_BY_NAME = {spec.name: spec for spec in _SEGMENT_SPECS}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def generate_saas_cohort(
    n_accounts: int = 1200,
    n_months: int = 18,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic longitudinal B2B SaaS dataset.

    Returns a DataFrame with one row per active (account_id, month_idx) snapshot.
    For months 0..(n_months-2), `churn_next_30d` is 0 or 1 indicating whether the
    account churns before month_idx + 1. For the final live snapshot (n_months - 1),
    `churn_next_30d` is NaN (future outcome not yet observed).
    """
    rng = np.random.default_rng(seed)

    start_date = pd.Timestamp("2024-01-01")
    month_dates = [
        (start_date + pd.DateOffset(months=m)).strftime("%Y-%m-%d") for m in range(n_months)
    ]

    seg_names = [s.name for s in _SEGMENT_SPECS]
    seg_probs = [s.share for s in _SEGMENT_SPECS]
    account_segments = rng.choice(seg_names, size=n_accounts, p=seg_probs)

    rows: list[dict[str, object]] = []

    for idx in range(n_accounts):
        account_id = f"ACC-{idx + 1:04d}"
        prefix = _COMPANY_PREFIXES[idx % len(_COMPANY_PREFIXES)]
        suffix = _COMPANY_SUFFIXES[(idx // len(_COMPANY_PREFIXES)) % len(_COMPANY_SUFFIXES)]
        cohort_tag = idx // (len(_COMPANY_PREFIXES) * len(_COMPANY_SUFFIXES)) + 1
        company_name = f"{prefix} {suffix}" if cohort_tag == 1 else f"{prefix} {suffix} {cohort_tag}"

        segment = str(account_segments[idx])
        spec = _SPEC_BY_NAME[segment]

        # Base ARR and seat configuration
        base_arr = float(
            np.clip(
                rng.lognormal(mean=spec.arr_log_mean, sigma=spec.arr_log_std),
                spec.arr_min,
                spec.arr_max,
            )
        )
        base_arr = round(base_arr, 2)
        contracted_seats = int(
            max(
                5,
                round(
                    (base_arr / 10_000.0)
                    * spec.seats_per_10k_arr
                    * rng.uniform(0.85, 1.18)
                ),
            )
        )

        # Staggered acquisition: 90% active from month 0, 10% onboard in months 1..7
        if rng.random() < 0.90:
            start_month = 0
            initial_tenure = int(rng.integers(2, 34))
        else:
            start_month = int(rng.integers(1, min(8, n_months - 5)))
            initial_tenure = 0

        contract_term = 12 if segment == "SMB" else int(rng.choice([12, 24], p=[0.7, 0.3]))
        renewal_offset = int(rng.integers(0, contract_term))

        # Latent customer health & treatment sensitivity (unobserved by ML models)
        health = float(rng.normal(0.35, 0.55))
        usage_drift = float(rng.normal(0.0, 0.035))
        treatment_sensitivity = float(np.clip(rng.normal(1.0, 0.16), 0.70, 1.35))

        # Rolling state buffers strictly tracking past observations up to current month t
        sessions_hist: list[float] = []
        tickets_hist: list[int] = []
        sla_hist: list[int] = []
        billing_hist: list[int] = []
        sponsor_hist: list[int] = []

        current_arr = base_arr
        alive = True

        for m in range(start_month, n_months):
            if not alive:
                break

            tenure_months = initial_tenure + (m - start_month)
            months_to_renewal = (contract_term - ((tenure_months + renewal_offset) % contract_term)) % contract_term

            # Evolve latent health with mean reversion + occasional adverse shocks
            adverse_shock = 0.0
            if rng.random() < 0.085:
                adverse_shock = -float(rng.uniform(0.55, 1.45))
            elif rng.random() < 0.045:
                adverse_shock = float(rng.uniform(0.30, 0.70))

            health = 0.78 * health + usage_drift + adverse_shock + float(rng.normal(0.0, 0.24))
            health = float(np.clip(health, -3.2, 2.4))

            # Mild ARR expansion on healthy renewals
            if months_to_renewal == 0 and m > start_month and health > 0.35 and rng.random() < 0.35:
                expansion = float(rng.uniform(1.04, 1.14))
                current_arr = round(min(current_arr * expansion, spec.arr_max * 1.25), 2)
                contracted_seats = int(max(contracted_seats, round(contracted_seats * expansion)))

            # Observable metrics at month m (strictly point-in-time)
            seat_util = float(np.clip(_sigmoid(0.75 + 0.85 * health + rng.normal(0.0, 0.22)), 0.08, 0.99))
            active_seats = int(max(1, min(contracted_seats, round(contracted_seats * seat_util))))
            realized_util = active_seats / max(contracted_seats, 1)

            engagement_mult = float(np.clip(math.exp(0.28 * health + rng.normal(0.0, 0.11)), 0.22, 2.4))
            weekly_active_sessions = round(
                max(1.0, active_seats * spec.base_sessions_per_seat * engagement_mult),
                1,
            )

            # Support friction & SLA breaches
            friction = max(0.0, -health)
            expected_tickets = spec.base_tickets * (1.0 + 1.15 * friction + (0.9 if adverse_shock < -0.5 else 0.0))
            support_tickets_30d = int(rng.poisson(lam=max(0.2, expected_tickets)))

            sla_breach_prob = float(np.clip(0.04 + 0.14 * friction, 0.02, 0.55))
            sla_breaches_30d = (
                int(rng.binomial(support_tickets_30d, sla_breach_prob))
                if support_tickets_30d > 0
                else 0
            )

            # Billing failures (higher when distressed or SMB)
            billing_prob = float(np.clip(spec.billing_fail_rate * (1.0 + 1.8 * friction), 0.005, 0.45))
            billing_failures_30d = int(rng.binomial(2, billing_prob))

            # Executive sponsor change (more consequential in Mid-Market & Enterprise)
            sponsor_prob = 0.032 + (0.045 if health < -0.7 else 0.0)
            exec_sponsor_changed = int(rng.random() < sponsor_prob)

            # NPS (-100..100) and CSAT (1.0..5.0)
            nps_score = int(
                np.clip(
                    round(28.0 + 28.0 * health - 6.0 * sla_breaches_30d + rng.normal(0.0, 14.0)),
                    -100,
                    100,
                )
            )
            csat_score = round(
                float(
                    np.clip(
                        3.95 + 0.42 * health - 0.18 * sla_breaches_30d + rng.normal(0.0, 0.28),
                        1.0,
                        5.0,
                    )
                ),
                2,
            )

            # Update strictly past-and-present histories to compute realistic churn hazard
            sessions_hist.append(weekly_active_sessions)
            tickets_hist.append(support_tickets_30d)
            sla_hist.append(sla_breaches_30d)
            billing_hist.append(billing_failures_30d)
            sponsor_hist.append(exec_sponsor_changed)

            usage_delta_60d = (
                (sessions_hist[-1] - sessions_hist[-3]) / max(sessions_hist[-3], 1.0)
                if len(sessions_hist) >= 3
                else 0.0
            )
            tickets_prior = tickets_hist[-4:-1]
            prior_ticket_mean = float(np.mean(tickets_prior)) if tickets_prior else spec.base_tickets
            ticket_spike = support_tickets_30d / max(prior_ticket_mean, 0.5)
            sla_90d = sum(sla_hist[-3:])
            billing_90d = sum(billing_hist[-3:])
            sponsor_90d = 1 if any(sponsor_hist[-3:]) else 0

            # Nonlinear churn hazard model (depends strictly on <= m signals + noise)
            # Reflects real B2B SaaS multi-way interactions: renewal cliff, onboarding
            # adoption cliff, sponsor turnover x SLA friction, and involuntary billing risk.
            logit = spec.base_churn_logit

            # 1. Renewal-cliff nonlinear interactions (B2B SaaS churn clusters near renewal)
            if months_to_renewal <= 1:
                logit += 1.45
                if usage_delta_60d < -0.18:
                    logit += 2.15
                if realized_util < 0.48:
                    logit += 1.95
                if sponsor_90d:
                    logit += 2.35
                if nps_score < 5:
                    logit += 1.35
            elif months_to_renewal == 2:
                logit += 0.65
                if usage_delta_60d < -0.25 and realized_util < 0.50:
                    logit += 1.65
                if sponsor_90d and sla_90d >= 1:
                    logit += 1.80

            # 2. Involuntary & payment distress (especially potent for SMB or low-util)
            if billing_90d >= 2:
                logit += 2.35 if segment == "SMB" else 1.55
            elif billing_90d == 1:
                logit += 0.85 if realized_util < 0.55 else 0.25

            # 3. Onboarding adoption cliff (early-tenure accounts that fail to activate seats)
            if tenure_months <= 4 and realized_util < 0.45:
                logit += 2.25
            elif tenure_months >= 12 and usage_delta_60d < -0.32 and ticket_spike > 1.7:
                logit += 2.05

            # 4. Support friction & executive escalation synergy
            if sla_90d >= 2 and csat_score < 3.35:
                logit += 1.85
            if ticket_spike > 2.2 and usage_delta_60d < -0.15:
                logit += 1.35
            if segment in ("Mid-Market", "Enterprise") and sponsor_90d and sla_90d >= 2:
                logit += 1.90

            # 5. Mild continuous main effects
            if usage_delta_60d < -0.12:
                logit += 1.15 * min(0.85, abs(usage_delta_60d))
            if realized_util < 0.40:
                logit += 1.30 * (0.40 - realized_util)
            if nps_score < -15:
                logit += 0.65

            # Irreducible behavioral noise
            logit += float(rng.normal(0.0, 0.30))

            true_churn_prob = _sigmoid(logit)

            if m < n_months - 1:
                churn_next_30d: float | int = int(rng.random() < true_churn_prob)
            else:
                churn_next_30d = np.nan

            rows.append(
                {
                    "account_id": account_id,
                    "company_name": company_name,
                    "segment": segment,
                    "month_idx": m,
                    "snapshot_month": month_dates[m],
                    "arr_usd": current_arr,
                    "contracted_seats": contracted_seats,
                    "active_seats": active_seats,
                    "weekly_active_sessions": weekly_active_sessions,
                    "nps_score": nps_score,
                    "csat_score": csat_score,
                    "support_tickets_30d": support_tickets_30d,
                    "sla_breaches_30d": sla_breaches_30d,
                    "billing_failures_30d": billing_failures_30d,
                    "exec_sponsor_changed": exec_sponsor_changed,
                    "tenure_months": tenure_months,
                    "months_to_renewal": months_to_renewal,
                    "treatment_sensitivity": round(treatment_sensitivity, 4),
                    "churn_next_30d": churn_next_30d,
                }
            )

            if churn_next_30d == 1:
                alive = False

    df = pd.DataFrame(rows)
    df = df.sort_values(["month_idx", "account_id"]).reset_index(drop=True)
    return df
