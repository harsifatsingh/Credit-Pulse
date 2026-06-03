# CreditPulse MLOps

Governed banking MLOps accelerator for reproducible credit-risk model delivery.

This project is built for the exact skill set behind enterprise AI infrastructure roles: Python
modules instead of notebooks, repeatable training, MLflow-ready tracking, governance gates, audit
artifacts, model serving, CI, and cloud deployment templates for Azure and Databricks.

## Why This Project Stands Out

Most ML portfolio projects stop at a model score. CreditPulse treats the model as one part of an
enterprise delivery system:

- Reproducible synthetic banking dataset with deterministic seeds.
- Production-style Python package with CLI, tests, typed interfaces, and no required notebooks.
- Credit-risk model trained as a portable model bundle with an explicit input/output signature.
- Governance gates for AUC, sensitive-feature exclusion, group fairness, and feature drift.
- Model card, governance report, LLM policy-review artifact, metrics, and model signature.
- Optional MLflow logging with a local fallback, so the demo works even before platform setup.
- FastAPI inference service with Pydantic request validation.
- Azure Container Apps, Docker, Databricks Asset Bundle, and GitHub Actions templates.

## Role Fit Matrix

| Job description signal | Where it appears in this repo |
| --- | --- |
| MLOps strategy and repeatable AI/ML delivery | `src/creditpulse/pipeline.py`, `Makefile`, `.github/workflows/ci.yml` |
| Enterprise governance | `src/creditpulse/governance.py`, `docs/model-risk-control-map.md` |
| Production Python modules | `src/creditpulse/*`, no notebook dependency |
| MLflow | `src/creditpulse/mlflow_tracking.py`, optional `.[mlflow]` extra |
| Azure and cloud knowledge | `deploy/azure/container-app.bicep`, `deploy/docker/Dockerfile` |
| Databricks Platform | `deploy/databricks/bundle.yml`, `deploy/databricks/train_workflow.py` |
| TDD and documentation | `tests/*`, `docs/*` |
| LLM solution experience | `src/creditpulse/llm_review.py`, policy-review adapter pattern |
| Git/GitHub workflow | CI, structured repo, deterministic demo command |

## Architecture

```mermaid
flowchart LR
    A["Synthetic banking events"] --> B["Feature contract"]
    B --> C["Train reproducible model"]
    C --> D["Evaluate metrics"]
    C --> E["Package model bundle"]
    D --> F["Governance gates"]
    E --> G["FastAPI serving"]
    F --> H["Model card and audit report"]
    H --> I["LLM policy review"]
    E --> J["MLflow optional tracking"]
    E --> K["Azure / Databricks deploy templates"]
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,api,mlflow]"
make demo
```

The demo command creates:

- `data/raw/credit_events.csv`
- `artifacts/creditpulse_model.pkl`
- `artifacts/metrics.json`
- `artifacts/signature.json`
- `reports/generated/model_card.md`
- `reports/generated/governance_report.json`
- `reports/generated/llm_policy_review.md`

Run tests:

```bash
make test
```

Serve the model after `make demo`:

```bash
uvicorn creditpulse.api:app --host 0.0.0.0 --port 8000
```

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "annual_income": 82000,
    "credit_utilization": 0.42,
    "debt_to_income": 0.31,
    "delinquency_count": 0,
    "relationship_tenure_months": 48,
    "monthly_cash_flow": 4715,
    "recent_credit_inquiries": 1,
    "digital_activity_score": 0.74,
    "employment_status": "salaried",
    "customer_segment": "mass_market"
  }'
```

## Demo Narrative

The strongest way to present this project in an interview:

1. "I built this as an enterprise MLOps project, so the unit of value is not only the model. It is
   the repeatable path from data to governed deployment."
2. "The training pipeline refuses to package a model unless it clears governance gates."
3. "The model card and policy review are generated artifacts, not manually written documents."
4. "Cloud deployment files are separated from the local core, which keeps the demo reproducible
   while showing how it would move into Azure or Databricks."

## Repository Layout

```text
src/creditpulse/          Production package
tests/                    Unit and pipeline tests
configs/                  Model, feature, and governance settings
docs/                     Architecture and model-risk documentation
deploy/azure/             Azure Container Apps template
deploy/databricks/        Databricks Asset Bundle workflow
deploy/docker/            API container
reports/generated/        Demo-generated audit artifacts
```

## Recruiter-Visible Outcomes

After running the demo, open `reports/generated/model_card.md` and
`reports/generated/governance_report.json`. Those two files show the strongest signal: this is a
model delivery system with controls, not a one-off classifier.

## More Documentation

- `docs/architecture.md`: system design and delivery flow
- `docs/data-card.md`: synthetic data purpose, excluded fields, and limitations
- `docs/model-risk-control-map.md`: executable governance controls
- `docs/failure-modes-and-remediation.md`: what to do when a gate fails
- `docs/recruiter-demo-script.md`: how to present the project in interviews
- `SECURITY.md`: security and responsible AI notes
