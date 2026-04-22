using Statistics

mse(yhat, y) = mean((yhat .- y) .^ 2)
rmse(yhat, y) = sqrt(mse(yhat, y))
mae(yhat, y) = mean(abs.(yhat .- y))

function r2(yhat, y)
    ss_res = sum((yhat .- y) .^ 2)
    ss_tot = sum((y .- mean(y)) .^ 2)
    return 1 - ss_res / ss_tot
end

"""
Symmetric MAPE with epsilon guard for near-zero targets.
"""
function smape(yhat, y; eps=1e-8)
    denom = abs.(yhat) .+ abs.(y) .+ eps
    return 200 * mean(abs.(yhat .- y) ./ denom)
end

"""
QLIKE for volatility forecasts: mean(log(sigma2_hat) + sigma2_true / sigma2_hat).
Lower is better.
"""
function qlike(sigma2_hat, sigma2_true; eps=1e-8)
    p = max.(sigma2_hat, eps)
    t = max.(sigma2_true, eps)
    return mean(log.(p) .+ t ./ p)
end

function regression_report(yhat, y)
    return Dict(
        :mse => mse(yhat, y),
        :rmse => rmse(yhat, y),
        :mae => mae(yhat, y),
        :r2 => r2(yhat, y),
        :smape => smape(yhat, y),
    )
end
