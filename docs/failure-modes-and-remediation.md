# Failure Modes and Remediation

This document explains what to do when a release candidate fails a governance gate.

## Minimum AUC Fails

Likely causes:

- feature contract changed,
- training data distribution changed,
- model hyperparameters were weakened,
- target prevalence shifted.

Remediation:

- compare current metrics to the last accepted model,
- inspect feature importances,
- validate the train/test split and target distribution,
- retrain with approved hyperparameter changes,
- document the outcome in the model card.

## Group TPR or Approval Gap Fails

Likely causes:

- small support for one group,
- threshold change,
- feature proxy effect,
- data shift concentrated in one group.

Remediation:

- inspect support and confusion matrix by group,
- assess whether the threshold should be calibrated,
- review proxy features with model-risk stakeholders,
- hold deployment until the fairness review is complete.

## Drift Gate Fails

Likely causes:

- serving population changed,
- upstream feature calculation changed,
- missing or stale input data,
- data contract was silently modified.

Remediation:

- identify highest-PSI features,
- compare upstream data statistics,
- validate feature engineering code,
- retrain only after confirming the new population is expected.

## Blocked Feature Gate Fails

Likely causes:

- feature list was modified without review,
- protected attribute was accidentally added,
- target leakage entered the feature contract.

Remediation:

- remove the blocked field,
- add a regression test,
- regenerate model signature and reports,
- document the incident in the pull request.

