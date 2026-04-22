# Debugging Checklist

## Data And Shapes

- Confirm date sort ascending.
- Confirm split sizes and no overlap.
- Check `size(X)` and `length(y)` match.
- For sequences, verify tensor shape is `L x n_features x n_samples`.

## Leakage

- Ensure scaler is fit on train only.
- Ensure OOF predictions are generated fold-by-fold.
- Ensure no future rows enter feature windows for current target.

## Training Stability

- If NaN loss: reduce learning rate, clip gradients, check target scale.
- If no learning: inspect baseline and feature variance.
- If overfit: add dropout, reduce hidden units, shorten training.

## Evaluation

- Validate in `testmode` for dropout models.
- Confirm metric functions receive aligned vectors.
- Plot first 200 predictions to spot index shifts.
