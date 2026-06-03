from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROVINCES = np.array(["ON", "QC", "BC", "AB", "MB", "NS"])
EMPLOYMENT = np.array(["salaried", "self_employed", "student", "retired", "contract"])
SEGMENTS = np.array(["new_to_bank", "mass_market", "affluent", "small_business"])


def generate_credit_events(rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic synthetic banking data with controllable risk patterns."""
    if rows < 100:
        raise ValueError("rows must be at least 100 for stable train/test splits")

    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(43, 13, rows), 18, 82).round().astype(int)
    income = rng.lognormal(mean=11.1, sigma=0.45, size=rows)
    income = np.clip(income, 18000, 260000)
    utilization = rng.beta(2.2, 4.2, rows)
    delinquency = rng.poisson(lam=np.clip(utilization * 1.7, 0.05, 2.2), size=rows)
    debt_to_income = np.clip(rng.normal(0.32 + utilization * 0.35, 0.12, rows), 0.03, 0.95)
    tenure = np.clip(rng.gamma(shape=2.1, scale=24, size=rows), 1, 240)
    inquiries = rng.poisson(lam=0.8 + utilization * 1.9, size=rows)
    digital_activity = np.clip(rng.normal(0.56 + tenure / 900, 0.18, rows), 0, 1)

    employment = rng.choice(EMPLOYMENT, size=rows, p=[0.58, 0.14, 0.10, 0.08, 0.10])
    segment = rng.choice(SEGMENTS, size=rows, p=[0.23, 0.48, 0.18, 0.11])
    province = rng.choice(PROVINCES, size=rows, p=[0.44, 0.20, 0.14, 0.12, 0.05, 0.05])

    monthly_cash_flow = income / 12 - (debt_to_income * income / 12)
    age_band = pd.cut(
        age,
        bins=[17, 29, 44, 59, 100],
        labels=["18-29", "30-44", "45-59", "60+"],
        right=True,
    ).astype(str)

    employment_risk = np.select(
        [employment == "contract", employment == "student", employment == "self_employed"],
        [0.30, 0.18, 0.12],
        default=0.0,
    )
    segment_risk = np.select(
        [segment == "new_to_bank", segment == "small_business", segment == "affluent"],
        [0.20, 0.11, -0.16],
        default=0.0,
    )
    stability = np.log1p(tenure) * -0.18 + digital_activity * -0.25
    risk_score = (
        -2.05
        + utilization * 3.7
        + debt_to_income * 2.45
        + delinquency * 0.58
        + inquiries * 0.24
        - np.log(income / 1000) * 0.22
        + employment_risk
        + segment_risk
        + stability
        + rng.normal(0, 0.12, rows)
    )
    probability = 1 / (1 + np.exp(-risk_score))
    target_default = rng.binomial(1, probability)

    frame = pd.DataFrame(
        {
            "client_id": [f"C{seed:02d}-{idx:06d}" for idx in range(rows)],
            "annual_income": income.round(2),
            "credit_utilization": utilization.round(4),
            "debt_to_income": debt_to_income.round(4),
            "delinquency_count": delinquency.astype(int),
            "relationship_tenure_months": tenure.round(1),
            "monthly_cash_flow": monthly_cash_flow.round(2),
            "recent_credit_inquiries": inquiries.astype(int),
            "digital_activity_score": digital_activity.round(4),
            "employment_status": employment,
            "customer_segment": segment,
            "province": province,
            "age_band": age_band,
            "target_default": target_default.astype(int),
        }
    )
    return frame


def train_test_split(
    frame: pd.DataFrame,
    test_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.05 and 0.5")
    rng = np.random.default_rng(seed)
    mask = rng.random(len(frame)) >= test_fraction
    return frame.loc[mask].reset_index(drop=True), frame.loc[~mask].reset_index(drop=True)


def write_dataset(frame: pd.DataFrame, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return output
