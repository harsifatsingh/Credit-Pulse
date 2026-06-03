# CreditPulse Model Card

Generated: 2026-06-03T21:46:58.516582+00:00

## Intended Use

CreditPulse estimates synthetic retail-credit default probability for a regulated banking MLOps
workflow. It is designed to demonstrate reproducible model delivery, governance gates, explainable
artifacts, and deployable interfaces. It is not intended for real credit decisions.

## Training Contract

- Target: `target_default`
- Decision threshold: `0.35`
- Inputs: `annual_income, credit_utilization, debt_to_income, delinquency_count, relationship_tenure_months, monthly_cash_flow, recent_credit_inquiries, digital_activity_score, employment_status, customer_segment`
- Blocked inputs: identifiers, geography, age band, and target leakage fields are excluded.

## Validation Metrics

- accuracy: 0.7140
- auc: 0.7806
- f1: 0.6531
- positive_rate: 0.4396
- precision: 0.6123
- recall: 0.6997
- specificity: 0.7230

## Governance Gates

- minimum_auc: PASS (observed=0.7806, threshold=0.72)
- group_tpr_gap: PASS (observed=0.0567, threshold=0.18)
- group_approval_gap: PASS (observed=0.0447, threshold=0.22)
- maximum_feature_psi: PASS (observed=0.0144, threshold=0.2)
- blocked_feature_exclusion: PASS (observed=none, threshold=no blocked columns in training signature)

Overall governance status: **PASS**

## Top Model Drivers

- credit_utilization: coefficient=0.6093
- delinquency_count: coefficient=0.5093
- debt_to_income: coefficient=0.3076
- recent_credit_inquiries: coefficient=0.2862
- customer_segment=affluent: coefficient=-0.2565
- employment_status=retired: coefficient=-0.1605
- customer_segment=mass_market: coefficient=-0.1587
- employment_status=salaried: coefficient=-0.1400
- digital_activity_score: coefficient=-0.1212
- monthly_cash_flow: coefficient=-0.0971
- employment_status=self_employed: coefficient=-0.0963
- employment_status=contract: coefficient=0.0835

## Known Limitations

- Data is synthetic and generated for portfolio demonstration.
- Governance thresholds are examples and should be calibrated with risk, legal, compliance, and
  model-risk stakeholders before production use.
- The included LLM policy review uses a deterministic local provider for testability. Production use
  should connect the same interface to approved Azure OpenAI infrastructure with logging controls.
