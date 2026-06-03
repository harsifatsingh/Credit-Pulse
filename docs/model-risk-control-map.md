# Model Risk Control Map

This document is the policy source used by the LLM policy-review adapter. It is intentionally short,
testable, and written as controls that can be mapped to executable evidence.

## Controls

### C1. Reproducibility

Training must be deterministic, parameterized, and runnable from a non-notebook entrypoint. The
pipeline must publish the seed, metrics, model signature, and model artifact path.

### C2. Sensitive Feature Exclusion

Identifiers, protected attributes, geography, and target leakage columns must not be part of the
training signature unless explicitly approved through model-risk review.

### C3. Performance Threshold

A binary credit-risk model must meet its configured minimum validation AUC before it is eligible for
deployment packaging.

### C4. Group Outcome Review

The model must publish group-level outcome metrics and fail the release gate when the configured
true-positive-rate or approval-rate gaps exceed threshold.

### C5. Drift Monitoring

The pipeline must publish feature-level population-stability index values. A release should be held
when maximum PSI exceeds the configured threshold.

### C6. Deployment Evidence

Every candidate model must include a model card, metrics artifact, model signature, and deployment
recommendation before stakeholder sign-off.

