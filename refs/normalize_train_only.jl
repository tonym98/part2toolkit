using Statistics

"""
A small standardization container so train statistics are reused on val/test.
"""
struct Standardizer
    mean::Matrix{Float32}
    std::Matrix{Float32}
end

"""
    fit_standardizer(X_train)

Fits columnwise mean/std on training features only.
Input shape: n_samples x n_features.
"""
function fit_standardizer(X_train::AbstractMatrix)
    mu = Float32.(mean(X_train, dims=1))
    sig = Float32.(std(X_train, dims=1))
    sig[sig .== 0f0] .= 1f0
    return Standardizer(mu, sig)
end

"""
    transform_standardizer(s, X)

Applies previously fit train statistics to any split.
"""
function transform_standardizer(s::Standardizer, X::AbstractMatrix)
    return Float32.((X .- s.mean) ./ s.std)
end

"""
    fit_transform_standardizer(X_train)

Convenience for train split.
"""
function fit_transform_standardizer(X_train::AbstractMatrix)
    s = fit_standardizer(X_train)
    return s, transform_standardizer(s, X_train)
end
