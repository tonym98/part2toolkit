using Statistics
using LinearAlgebra

"""
    fit_linear_meta(Z_train, y_train)

Fits an OLS meta learner with intercept.
Z_train: n_samples x n_models base predictions.
"""
function fit_linear_meta(Z_train::AbstractMatrix, y_train::AbstractVector)
    X = hcat(ones(Float32, size(Z_train, 1)), Float32.(Z_train))
    beta = X \ Float32.(y_train)
    return beta
end

"""
    predict_linear_meta(beta, Z)
"""
function predict_linear_meta(beta::AbstractVector, Z::AbstractMatrix)
    X = hcat(ones(Float32, size(Z, 1)), Float32.(Z))
    return X * beta
end

"""
    build_oof_matrix(base_model_fns, fold_splits, X, y)

Constructs leakage-safe out-of-fold matrix.
- base_model_fns: vector of callables (Xtr, ytr, Xte) -> yhat
- fold_splits: vector of named tuples with train_idx/test_idx
"""
function build_oof_matrix(base_model_fns::Vector, fold_splits::Vector, X::AbstractMatrix, y::AbstractVector)
    n = size(X, 1)
    m = length(base_model_fns)
    Z = fill(Float32(NaN), n, m)

    for fold in fold_splits
        tr = fold.train_idx
        te = fold.test_idx
        for (j, f) in enumerate(base_model_fns)
            Z[te, j] = Float32.(f(X[tr, :], y[tr], X[te, :]))
        end
    end

    if any(isnan.(Z))
        error("OOF matrix has NaNs. Ensure folds cover all rows exactly once in test_idx.")
    end

    return Z
end
