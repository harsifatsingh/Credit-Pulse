from __future__ import annotations

from pathlib import Path


def log_run_if_available(
    experiment_name: str,
    metrics: dict[str, float],
    artifact_paths: list[Path],
) -> bool:
    """Log metrics and artifacts to MLflow when installed, otherwise stay deterministic locally."""
    try:
        import mlflow
    except Exception:
        return False

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run():
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(name, float(value))
        for path in artifact_paths:
            if path.exists():
                mlflow.log_artifact(str(path))
    return True
