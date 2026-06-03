# Credit Pulse

Governed MLOps system for reproducible credit-risk model delivery.

Credit Pulse started from a practical question: what would it take to move a tabular ML model past a
notebook and into a delivery path that could survive review, testing, deployment, and monitoring?
The project focuses on the parts of applied ML that usually get skipped in small demos: repeatable
training, explicit feature contracts, model packaging, release gates, audit evidence, and a serving
interface that uses the same artifact produced by the pipeline.

## What It Does

Most ML projects stop at a validation score. Credit Pulse treats the model as one part of a complete
delivery system:

- Reproducible synthetic banking dataset with deterministic seeds.
- Production-style Python package with CLI, tests, typed interfaces, and no required notebooks.
- Credit-risk model trained as a portable model bundle with an explicit input/output signature.
- Governance gates for AUC, sensitive-feature exclusion, group fairness, and feature drift.
- Model card, governance report, LLM policy-review artifact, metrics, and model signature.
- Optional MLflow logging with a local fallback, so the demo works even before platform setup.
- FastAPI inference service with Pydantic request validation.
- Azure Container Apps, Docker, Databricks Asset Bundle, and GitHub Actions templates.

## Technical Highlights

| Area | Implementation |
| --- | --- |
| Reproducible pipeline | `src/creditpulse/pipeline.py`, deterministic seeds, CLI entrypoints |
| Feature contract | `src/creditpulse/features.py`, packaged train-time schema |
| Model governance | `src/creditpulse/governance.py`, executable release gates |
| Audit evidence | generated model cards, metrics, signatures, and governance reports |
| Model tracking | optional MLflow integration with local fallback |
| Serving | FastAPI endpoint with Pydantic request validation |
| Cloud handoff | Docker, Azure Container Apps, and Databricks Asset Bundle templates |
| Quality workflow | Ruff, mypy, pytest, GitHub Actions |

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

## Design Notes

The project intentionally keeps the core workflow runnable on a laptop while still modeling the way
the same system could be handed off to a larger platform. The training and governance code does not
depend on notebooks, cloud accounts, or a running tracking server. Optional integrations are isolated
so the local demo remains deterministic and the deployment pieces can evolve independently.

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

## Generated Evidence

After running the demo, open `reports/generated/model_card.md` and
`reports/generated/governance_report.json`. Those two files summarize the release candidate:
performance metrics, feature contract, blocked-feature checks, group metrics, drift values, and the
final governance decision.

## More Documentation

- `docs/architecture.md`: system design and delivery flow
- `docs/data-card.md`: synthetic data purpose, excluded fields, and limitations
- `docs/model-risk-control-map.md`: executable governance controls
- `docs/failure-modes-and-remediation.md`: what to do when a gate fails
- `SECURITY.md`: security and responsible AI notes
