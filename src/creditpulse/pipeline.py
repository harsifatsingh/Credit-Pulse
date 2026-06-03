from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from creditpulse.config import ProjectConfig
from creditpulse.data import generate_credit_events, train_test_split, write_dataset
from creditpulse.governance import evaluate_governance
from creditpulse.metrics import binary_classification_metrics
from creditpulse.mlflow_tracking import log_run_if_available
from creditpulse.model import train_credit_model
from creditpulse.model_card import write_model_card
from creditpulse.registry import register_local_model


def run_training_pipeline(
    config: ProjectConfig,
    rows: int,
    artifact_dir: str | Path,
    report_dir: str | Path,
) -> dict[str, Any]:
    artifact_root = Path(artifact_dir)
    report_root = Path(report_dir)
    data_path = Path("data/raw/credit_events.csv")
    frame = generate_credit_events(rows=rows, seed=config.random_seed)
    write_dataset(frame, data_path)

    train_frame, validation_frame = train_test_split(frame, seed=config.random_seed)
    bundle = train_credit_model(
        train_frame,
        numeric=config.features.numeric,
        categorical=config.features.categorical,
        settings=config.model,
    )

    probabilities = bundle.predict_proba(validation_frame)
    metrics = binary_classification_metrics(
        validation_frame[bundle.target].astype(int).to_numpy(),
        probabilities,
        bundle.threshold,
    )
    governance = evaluate_governance(bundle, validation_frame, train_frame, config.governance)
    registered = register_local_model(bundle, artifact_root, metrics)
    model_card = write_model_card(bundle, metrics, governance, report_root / "model_card.md")
    governance_path = report_root / "governance_report.json"
    governance_path.parent.mkdir(parents=True, exist_ok=True)
    governance_path.write_text(_json_dumps(governance.to_dict()))

    mlflow_logged = log_run_if_available(
        experiment_name=config.project_name,
        metrics={key: float(value) for key, value in metrics.items() if isinstance(value, float)},
        artifact_paths=[
            registered.model_path,
            registered.metrics_path,
            registered.signature_path,
            model_card,
        ],
    )

    return {
        "data_path": data_path,
        "registered_model": registered,
        "model_card": model_card,
        "governance_report": governance_path,
        "metrics": metrics,
        "governance_passed": governance.passed,
        "mlflow_logged": mlflow_logged,
    }


def load_frame(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _json_dumps(payload: Any) -> str:
    import json

    return json.dumps(payload, indent=2, sort_keys=True)
