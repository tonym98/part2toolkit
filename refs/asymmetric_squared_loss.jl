"""
    asymmetric_squared_loss(yhat, y; lambda_under=2.0, lambda_over=1.0)

Weighted MSE for risk forecasts. This is NOT a Merton trading objective.
Useful when underprediction should be penalized more than overprediction.
"""
function asymmetric_squared_loss(yhat, y; lambda_under::Real=2.0, lambda_over::Real=1.0)
    err = yhat .- y
    w = ifelse.(err .< 0, lambda_under, lambda_over)
    return mean(w .* (err .^ 2))
end

"""
Flux-ready closure.
"""
function asymmetric_squared_loss_fn(; lambda_under::Real=2.0, lambda_over::Real=1.0)
    return (yhat, y) -> asymmetric_squared_loss(yhat, y; lambda_under=lambda_under, lambda_over=lambda_over)
end
