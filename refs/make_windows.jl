"""
    make_windows(X, y, L; horizon=1, stride=1)

Creates sliding windows for sequence models.
- X: n_samples x n_features
- y: n_samples vector
Returns (Xw, yw):
- Xw shape: L x n_features x n_windows
- yw shape: n_windows
"""
function make_windows(X::AbstractMatrix, y::AbstractVector, L::Integer; horizon::Integer=1, stride::Integer=1)
    n = size(X, 1)
    nfeat = size(X, 2)
    length(y) == n || error("X and y must have same number of rows")
    L > 0 || error("L must be > 0")
    horizon > 0 || error("horizon must be > 0")
    stride > 0 || error("stride must be > 0")

    last_start = n - L - horizon + 1
    last_start >= 1 || error("Not enough rows for L and horizon")

    starts = collect(1:stride:last_start)
    nw = length(starts)

    Xw = Array{Float32}(undef, L, nfeat, nw)
    yw = Array{Float32}(undef, nw)

    for (k, s) in enumerate(starts)
        Xw[:, :, k] = Float32.(X[s:s+L-1, :])
        yw[k] = Float32(y[s + L + horizon - 1])
    end

    return Xw, yw
end

"""
    flatten_windows(Xw)

Flattens L x n_features x n_windows to n_windows x (L*n_features)
for linear baselines.
"""
function flatten_windows(Xw::Array{Float32,3})
    L, nfeat, nw = size(Xw)
    return reshape(permutedims(Xw, (2, 1, 3)), L * nfeat, nw)'
end
