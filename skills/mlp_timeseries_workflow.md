# MLP Time-Series Workflow

For fixed-window tabular forecasting.

## Pipeline

1. Build chronological splits with `refs/chrono_split.jl`.
2. Normalize features using `refs/normalize_train_only.jl`.
3. Convert to windows with `refs/make_windows.jl`.
4. Flatten windows for MLP input.
5. Train with `refs/mlp_train_loop.jl`.
6. Evaluate using `refs/metrics.jl` and visualize via `refs/plot_predictions.jl`.

## Recommended Defaults

- Window length `L=5` to `L=20`
- Hidden sizes `[64, 32]`
- Dropout `0.1` to `0.3`
- Adam `lr=1e-3`
- Early stopping on validation MSE

## Failure Modes

- Validation much worse than train: reduce width/depth, increase dropout.
- All metrics poor: revisit features and target transformation.
- Unrealistically good test score: check leakage in scaling or windowing.
