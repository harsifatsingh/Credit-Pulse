# Architecture

CreditPulse is organized as a small enterprise ML platform slice. The goal is to demonstrate how a
model moves from reproducible training into governed delivery with enough controls to be credible in
a regulated bank.

## Design Principles

- Keep experiments out of the serving path.
- Store model signatures beside model artifacts.
- Treat governance checks as executable gates.
- Generate audit evidence from the pipeline, not from manual copy/paste.
- Make cloud integrations optional so local development remains deterministic.

## Component Map

| Component | Responsibility |
| --- | --- |
| `data.py` | Deterministic synthetic banking data generator |
| `features.py` | Feature contract, category capture, numeric scaling |
| `model.py` | Logistic risk model and model bundle |
| `metrics.py` | Dependency-light classification metrics |
| `governance.py` | Fairness, drift, performance, and blocked-column checks |
| `registry.py` | Local model registry artifact writer |
| `model_card.py` | Auditable model card generation |
| `llm_review.py` | Provider-agnostic LLM policy review adapter |
| `api.py` | FastAPI inference endpoint with Pydantic validation |
| `pipeline.py` | Orchestration across the delivery workflow |

## Delivery Flow

1. Generate synthetic banking events with a fixed seed.
2. Split train and validation data deterministically.
3. Infer a feature contract from training data only.
4. Train the model and freeze the feature contract into the bundle.
5. Evaluate discrimination, precision, recall, and positive prediction rate.
6. Run governance gates:
   - minimum AUC
   - sensitive/identifier feature exclusion
   - true-positive-rate gap by age band
   - approval-rate gap by age band
   - population-stability index for feature drift
7. Register the model bundle, metrics, and signature.
8. Generate a model card and policy-review artifact.
9. Optionally log artifacts to MLflow.
10. Serve the same bundle through the API.

## Production Hardening Backlog

- Replace local pickle registry with approved MLflow Model Registry stages.
- Add Azure Key Vault references for service credentials.
- Add online/offline feature parity tests against a managed feature store.
- Add model rollback automation tied to drift alerts.
- Replace deterministic LLM provider with an approved Azure OpenAI deployment and prompt logging.
- Add Databricks jobs permissions and cluster policies through Terraform.

