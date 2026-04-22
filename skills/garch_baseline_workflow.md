# GARCH Baseline Workflow

Use this as the baseline for volatility tasks before deep models.

## Target Definition

- Returns: `r_t`
- Volatility proxy: `sigma2_t = (100 * r_t)^2`

## Minimal Steps

1. Create chronological train/val/test split.
2. Fit a variance baseline on train only:
   - GARCH(1,1).
   - If `ARCHModels` is missing, install it in-session via `Pkg.add("ARCHModels")`.
3. Roll one-step-ahead predictions on val/test.
4. Compare against naive variance forecast (`rolling mean of sigma2`).

## Diagnostics

- RMSE on `sigma2`
- QLIKE
- VaR backtest hit-rate and Kupiec LR

## Notes from Chapter 10 extraction

- Volatility (`(100*r)^2`) is more predictable than raw returns.
- Simple linear AR baselines are strong and should always be included.

## Runtime Policy

- Default policy is install-and-run for GARCH packages.
- Do not silently swap to EWMA in this workflow.
