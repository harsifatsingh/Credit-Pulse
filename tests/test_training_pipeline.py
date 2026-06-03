from creditpulse.config import load_config
from creditpulse.pipeline import run_training_pipeline
from creditpulse.registry import load_model_bundle


def test_training_pipeline_writes_auditable_artifacts(tmp_path):
    config = load_config("configs/project.json")
    result = run_training_pipeline(
        config=config,
        rows=1200,
        artifact_dir=tmp_path / "artifacts",
        report_dir=tmp_path / "reports",
    )

    assert result["registered_model"].model_path.exists()
    assert result["registered_model"].metrics_path.exists()
    assert result["model_card"].exists()
    assert result["governance_report"].exists()

    bundle = load_model_bundle(result["registered_model"].model_path)
    assert bundle.signature["target"] == "target_default"
    assert "annual_income" in bundle.signature["inputs"]

