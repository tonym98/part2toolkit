# Evaluation And Reporting

Use a standard report block for every experiment.

## Core Metrics

- RMSE
- MAE
- R2
- sMAPE
- QLIKE (volatility only)

## Comparison Table

Always include:

- Naive baseline
- Linear baseline
- MLP/LSTM model
- Stacking model (if used)

## Plot Set

- Time overlay: actual vs predicted
- Parity scatter
- Residual series or histogram

## Reporting Template

- Data span and split boundaries
- Window length and horizon
- Features used
- Hyperparameters
- Best validation epoch
- Final test metrics
- Leakage checks passed
- State clearly whether each metric is train, validation, or test.
- If selecting models or hyperparameters, use validation only and keep test for final report.
