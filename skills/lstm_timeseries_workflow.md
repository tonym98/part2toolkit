# LSTM Time-Series Workflow

For sequential models using `L x features x batch` tensors.

## Pipeline

1. Chronological split first.
2. Fit train-only normalization.
3. Build sequence windows with `refs/make_windows.jl`.
4. Train with `refs/lstm_train_loop.jl`.
5. Compare against linear flattened-window baseline.

## Design Notes

- Start with small hidden size (8-32).
- Use dropout on final hidden state.
- Keep sequence length modest unless data is large.
- Evaluate in `testmode` with dropout disabled.

## Chapter 10 extraction pattern

- Simple RNN/LSTM loops process each time step, then predict from final hidden state.
- LSTM can help on persistent volatility signals, but may overfit on short data.
