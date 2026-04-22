# Stacking Without Leakage

Stacking fails if OOF predictions are contaminated.

## Rules

- Base models for meta-training must be out-of-fold only.
- Use chronological folds, not random K-fold, for time series.
- For each fold:
  - Train base model on fold train segment.
  - Predict only fold test segment.
- Concatenate fold predictions into OOF matrix `Z`.
- Fit meta learner on `Z` and true `y` aligned to OOF rows.
- Refit base models on full train before final test inference.

## Implementation Anchor

Use `refs/stacking_template.jl` for OOF matrix construction and linear meta learner.
