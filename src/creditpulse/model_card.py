from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from creditpulse.governance import GovernanceReport
from creditpulse.model import ModelBundle, coefficient_importance


def render_model_card(
    bundle: ModelBundle,
    metrics: dict[str, Any],
    governance: GovernanceReport,
) -> str:
    gate_lines = "\n".join(
        f"- {gate.name}: {'PASS' if gate.passed else 'FAIL'} "
        f"(observed={gate.observed}, threshold={gate.threshold})"
        for gate in governance.gates
    )
    importance_lines = "\n".join(
        f"- {item['feature']}: coefficient={item['coefficient']:.4f}"
        for item in coefficient_importance(bundle)
    )
    metric_lines = "\n".join(
        f"- {key}: {value:.4f}" if isinstance(value, float) else f"- {key}: {value}"
        for key, value in sorted(metrics.items())
    )
    input_names = bundle.feature_spec.numeric + bundle.feature_spec.categorical
    return f"""# CreditPulse Model Card

Generated: {datetime.now(timezone.utc).isoformat()}

## Intended Use

CreditPulse estimates synthetic retail-credit default probability for a regulated banking MLOps
workflow. It is designed to demonstrate reproducible model delivery, governance gates, explainable
artifacts, and deployable interfaces. It is not intended for real credit decisions.

## Training Contract

- Target: `{bundle.target}`
- Decision threshold: `{bundle.threshold}`
- Inputs: `{', '.join(input_names)}`
- Blocked inputs: identifiers, geography, age band, and target leakage fields are excluded.

## Validation Metrics

{metric_lines}

## Governance Gates

{gate_lines}

Overall governance status: **{'PASS' if governance.passed else 'FAIL'}**

## Top Model Drivers

{importance_lines}

## Known Limitations

- Data is synthetic and generated for portfolio demonstration.
- Governance thresholds are examples and should be calibrated with risk, legal, compliance, and
  model-risk stakeholders before production use.
- The included LLM policy review uses a deterministic local provider for testability. Production use
  should connect the same interface to approved Azure OpenAI infrastructure with logging controls.
"""


def write_model_card(
    bundle: ModelBundle,
    metrics: dict[str, Any],
    governance: GovernanceReport,
    path: str | Path,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_model_card(bundle, metrics, governance))
    return output
