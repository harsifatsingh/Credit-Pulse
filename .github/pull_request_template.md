## Summary

Describe the model, pipeline, governance, or deployment change.

## Validation

- [ ] `python -m ruff check src tests`
- [ ] `python -m mypy src`
- [ ] `python -m pytest -q`
- [ ] `python -m creditpulse.cli demo --rows 6000 --artifact-dir artifacts --report-dir reports/generated`

## Governance Checklist

- [ ] No identifier, geography, protected-attribute, or target-leakage fields were added to the
      training signature.
- [ ] Model card was regenerated when model behavior changed.
- [ ] Governance report was regenerated when thresholds, features, or training logic changed.
- [ ] Drift and group outcome gates still pass or have an explicit remediation note.
- [ ] Deployment templates do not contain secrets.

## Reviewer Notes

Add tradeoffs, risks, and follow-up work.

