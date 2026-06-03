# Security and Responsible AI Notes

CreditPulse is a portfolio project using synthetic data only. It is structured as if it were moving
through a regulated enterprise delivery path, so the controls below are intentionally explicit.

## Data Handling

- No real client, account, transaction, or credit-bureau data is included.
- Synthetic records are generated deterministically from `src/creditpulse/data.py`.
- Raw generated data and model binaries are ignored by Git.
- Identifiers, age band, geography, and target fields are blocked from the training signature by
  governance configuration.

## Secrets

- No cloud credentials, API keys, or tokens should be committed.
- Production deployment should retrieve secrets through managed identity and Azure Key Vault.
- LLM provider credentials should be injected through the runtime environment, not code.

## Model Risk

- The model is not approved for real credit decisions.
- The governance thresholds are example controls for demonstrating executable review gates.
- Any production adaptation would require review by model-risk, legal, compliance, privacy, and
  business stakeholders.

## Reporting Issues

For this portfolio repository, open a GitHub issue with:

- affected component,
- reproduction command,
- expected behavior,
- observed behavior,
- relevant report artifact, if available.

