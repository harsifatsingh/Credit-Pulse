from creditpulse.config import load_config
from creditpulse.data import generate_credit_events, train_test_split
from creditpulse.governance import evaluate_governance
from creditpulse.model import train_credit_model


def test_governance_report_contains_required_gates():
    config = load_config("configs/project.json")
    frame = generate_credit_events(rows=1000, seed=config.random_seed)
    train_frame, validation_frame = train_test_split(frame, seed=config.random_seed)
    bundle = train_credit_model(
        train_frame,
        numeric=config.features.numeric,
        categorical=config.features.categorical,
        settings=config.model,
    )

    report = evaluate_governance(bundle, validation_frame, train_frame, config.governance)
    names = {gate.name for gate in report.gates}
    assert {
        "minimum_auc",
        "group_tpr_gap",
        "group_approval_gap",
        "maximum_feature_psi",
        "blocked_feature_exclusion",
    } == names
    assert "age_band" not in bundle.signature["inputs"]
    assert "province" not in bundle.signature["inputs"]

