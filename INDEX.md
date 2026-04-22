# part2_toolkit Index

Quick navigation for exam pressure.

## Start Here By Task

- Volatility baseline vs neural net:
  - Notebook: notebooks/01_garch_vs_mlp_template.ipynb
  - Skills: skills/garch_baseline_workflow.md
  - Refs: refs/metrics.jl, refs/var_backtest_helpers.jl

- Sequence model (LSTM/VIX-style):
  - Notebook: notebooks/02_lstm_vix_template.ipynb
  - Skills: skills/lstm_timeseries_workflow.md
  - Refs: refs/make_windows.jl, refs/lstm_train_loop.jl

- Leakage-safe stacking:
  - Notebook: notebooks/03_stacking_template.ipynb
  - Skills: skills/stacking_no_leakage.md
  - Refs: refs/stacking_template.jl

## Skills Directory

- skills/time_series_guardrails.md: Non-negotiable anti-leakage rules.
- skills/garch_baseline_workflow.md: GARCH baseline process with install-if-missing policy.
- skills/garch_fallback_notes.md: Install-and-run notes for ARCHModels/GARCH.
- skills/mlp_timeseries_workflow.md: MLP forecasting workflow.
- skills/lstm_timeseries_workflow.md: LSTM forecasting workflow.
- skills/stacking_no_leakage.md: OOF and meta-learner rules.
- skills/evaluation_and_reporting.md: Report checklist and split discipline.
- skills/debugging_checklist.md: Fast troubleshooting.

## Refs Directory

- refs/chrono_split.jl: Chronological split + walk-forward windows.
- refs/normalize_train_only.jl: Train-only standardization utilities.
- refs/make_windows.jl: Sequence window creation and flattening.
- refs/metrics.jl: RMSE/MAE/R2/sMAPE/QLIKE and report helper.
- refs/plot_predictions.jl: Overlay and parity plots.
- refs/mlp_train_loop.jl: MLP builder and trainer.
- refs/lstm_train_loop.jl: LSTM regressor and trainer.
- refs/stacking_template.jl: OOF matrix and linear meta learner.
- refs/var_backtest_helpers.jl: Hits, Kupiec, Christoffersen, Basel zone.
- refs/merton_loss.jl: Decision-aligned trading objectives (growth/Sharpe).
- refs/asymmetric_squared_loss.jl: Weighted MSE (not Merton).

## Naming Safety

- Do not call weighted MSE "Merton loss".
- Use refs/merton_loss.jl only for return-position objectives.
- For this toolkit, install missing GARCH packages and run real GARCH(1,1).
