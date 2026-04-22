# Time-Series Guardrails

Use this checklist before training any model.

- Split chronologically. Never shuffle sequence targets.
- Fit scalers on train only; reuse those stats on val/test.
- Build windows only within each split boundary.
- If you use lagged features, generate lags first, then split.
- Keep a `gap` between train and val/test when leakage risk is high.
- Compare against a simple baseline (mean, AR/linear, or persistence).
- Evaluate with at least one scale metric (RMSE) and one robust metric (MAE).
- For volatility targets, report QLIKE and VaR hit diagnostics.
- Set seeds and log package versions for reproducibility.
- Inspect first/last rows of each split to confirm date order.
