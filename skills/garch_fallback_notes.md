# GARCH Install Notes

Use this to guarantee a real GARCH path in the notebook/runtime.

- Required baseline: GARCH(1,1) from a validated package.
- If package is missing, install it in-session and continue.
- Do not replace GARCH with EWMA unless explicitly instructed.

Recommended runtime pattern:

1. Try `using ARCHModels`.
2. If it fails, run `Pkg.add("ARCHModels")`.
3. Retry `using ARCHModels` and continue with GARCH(1,1).

What to report:

- RMSE and QLIKE on variance target
- VaR hit-rate, Kupiec LR, Basel zone
- Relative comparison to MLP/LSTM/stacking
