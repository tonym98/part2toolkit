using Statistics

"""
    var_hits(returns, var_series)

`var_series` is negative threshold (e.g. 5% VaR). Returns 1 on breach else 0.
"""
function var_hits(returns::AbstractVector, var_series::AbstractVector)
    length(returns) == length(var_series) || error("returns and var_series length mismatch")
    return Int.(returns .< var_series)
end

"""
    hit_rate(hits)
"""
hit_rate(hits::AbstractVector{<:Number}) = mean(hits)

"""
    kupiec_lr_uc(hits, alpha)

Kupiec unconditional coverage LR statistic.
Reference distribution: Chi-square with 1 dof.
"""
function kupiec_lr_uc(hits::AbstractVector{<:Integer}, alpha::Real)
    n = length(hits)
    x = sum(hits)
    p_hat = clamp(x / n, 1e-8, 1 - 1e-8)
    a = clamp(alpha, 1e-8, 1 - 1e-8)

    ll_null = (n - x) * log(1 - a) + x * log(a)
    ll_alt = (n - x) * log(1 - p_hat) + x * log(p_hat)
    return -2 * (ll_null - ll_alt)
end

"""
    christoffersen_independence(hits)

LR for hit independence using a 2-state Markov chain.
"""
function christoffersen_independence(hits::AbstractVector{<:Integer})
    length(hits) >= 2 || error("Need at least 2 hits")
    n00 = n01 = n10 = n11 = 0

    for t in 2:length(hits)
        prev = hits[t-1]
        curr = hits[t]
        if prev == 0 && curr == 0
            n00 += 1
        elseif prev == 0 && curr == 1
            n01 += 1
        elseif prev == 1 && curr == 0
            n10 += 1
        else
            n11 += 1
        end
    end

    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    pi0 = clamp(pi0, 1e-8, 1 - 1e-8)
    pi1 = clamp(pi1, 1e-8, 1 - 1e-8)
    pi = clamp(pi, 1e-8, 1 - 1e-8)

    ll_ind = n00 * log(1 - pi0) + n01 * log(pi0) + n10 * log(1 - pi1) + n11 * log(pi1)
    ll_iid = (n00 + n10) * log(1 - pi) + (n01 + n11) * log(pi)

    return -2 * (ll_iid - ll_ind)
end

"""
    expected_breaches(alpha; n_days=250)

Expected number of VaR breaches under nominal level alpha over n_days.
"""
function expected_breaches(alpha::Real; n_days::Integer=250)
    0 < alpha < 1 || error("alpha must be in (0,1)")
    n_days > 0 || error("n_days must be > 0")
    return n_days * alpha
end

"""
    basel_zone(n_breaches; n_days=250)

Basel traffic-light style classifier for 99% VaR over 250 days.
- 0:4   => Green
- 5:9   => Yellow
- 10+   => Red

If n_days != 250, this function still applies the same thresholds and returns
the same labels as a practical exam helper.
"""
function basel_zone(n_breaches::Integer; n_days::Integer=250)
    n_breaches >= 0 || error("n_breaches must be >= 0")
    n_days > 0 || error("n_days must be > 0")

    if n_breaches <= 4
        return "Green"
    elseif n_breaches <= 9
        return "Yellow"
    else
        return "Red"
    end
end
