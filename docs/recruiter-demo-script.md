# Recruiter Demo Script

Use this script when walking a recruiter or hiring manager through the repository.

## 60-Second Version

"This is CreditPulse MLOps, a governed ML delivery project for banking. Instead of only training a
classifier, I built the surrounding system an enterprise AI team needs: deterministic data
generation, modular Python training, model packaging, MLflow hooks, model cards, governance gates,
LLM-assisted policy review, FastAPI serving, CI, and Azure/Databricks deployment templates."

## What To Show First

1. Open `README.md` and point to the Role Fit Matrix.
2. Run `make demo`.
3. Open `reports/generated/model_card.md`.
4. Open `reports/generated/governance_report.json`.
5. Show `src/creditpulse/governance.py`.
6. Show `.github/workflows/ci.yml` and `deploy/databricks/bundle.yml`.

## Interview Talking Points

- "I separated experimental concerns from production modules."
- "The feature contract is captured at train time and shipped with the model."
- "The governance gates are executable and test-covered."
- "The LLM layer is behind a provider contract so the same code path can use a deterministic test
  client locally and an approved Azure OpenAI client in production."
- "The cloud templates are intentionally thin because platform-owned configuration should be
  managed separately from model code."

## Resume Bullet

Built CreditPulse MLOps, a governed banking ML delivery platform with deterministic training,
model-card generation, fairness and drift gates, MLflow-compatible tracking, FastAPI serving, CI,
and Azure/Databricks deployment templates.

