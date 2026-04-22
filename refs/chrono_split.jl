using Random

"""
    chrono_split(n; train_frac=0.7, val_frac=0.15, gap=0)

Chronological split for time series. Returns (train_idx, val_idx, test_idx).
A non-negative `gap` removes potentially leaky boundary rows between splits.
"""
function chrono_split(n::Integer; train_frac::Real=0.7, val_frac::Real=0.15, gap::Integer=0)
    n > 10 || error("Need at least 11 rows for a useful chrono split")
    0 < train_frac < 1 || error("train_frac must be in (0,1)")
    0 <= val_frac < 1 || error("val_frac must be in [0,1)")
    gap >= 0 || error("gap must be >= 0")

    train_end = floor(Int, n * train_frac)
    val_end = floor(Int, n * (train_frac + val_frac))

    train_end = clamp(train_end, 1, n)
    val_end = clamp(val_end, train_end, n)

    val_start = train_end + 1 + gap
    test_start = val_end + 1 + gap

    train_idx = collect(1:train_end)
    val_idx = val_start <= val_end ? collect(val_start:val_end) : Int[]
    test_idx = test_start <= n ? collect(test_start:n) : Int[]

    isempty(val_idx) && error("Validation split is empty. Reduce gap or adjust fractions.")
    isempty(test_idx) && error("Test split is empty. Reduce gap or adjust fractions.")

    return train_idx, val_idx, test_idx
end

"""
    walk_forward_windows(n; train_size, test_size, step=test_size, gap=0)

Creates rolling walk-forward windows for backtests.
Returns vector of named tuples: (train_idx, test_idx).
"""
function walk_forward_windows(n::Integer; train_size::Integer, test_size::Integer, step::Integer=test_size, gap::Integer=0)
    train_size > 0 || error("train_size must be > 0")
    test_size > 0 || error("test_size must be > 0")
    step > 0 || error("step must be > 0")
    gap >= 0 || error("gap must be >= 0")

    windows = NamedTuple[]
    train_start = 1
    train_end = train_start + train_size - 1

    while true
        test_start = train_end + 1 + gap
        test_end = test_start + test_size - 1
        test_end > n && break

        push!(windows, (train_idx=collect(train_start:train_end), test_idx=collect(test_start:test_end)))
        train_end += step
    end

    return windows
end
