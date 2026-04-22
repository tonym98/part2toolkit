using Plots

"""
    plot_predictions(y_true, y_pred; title_str="Forecast vs Actual", n_show=250)

Quick overlay plot for forecast diagnostics.
"""
function plot_predictions(y_true::AbstractVector, y_pred::AbstractVector; title_str::AbstractString="Forecast vs Actual", n_show::Integer=250)
    n = min(length(y_true), length(y_pred), n_show)
    idx = 1:n
    plt = plot(idx, y_true[idx], label="Actual", lw=2)
    plot!(plt, idx, y_pred[idx], label="Predicted", lw=2, ls=:dash)
    xlabel!(plt, "Time")
    ylabel!(plt, "Value")
    title!(plt, title_str)
    return plt
end

"""
Scatter parity plot: predicted vs actual.
"""
function parity_plot(y_true::AbstractVector, y_pred::AbstractVector; title_str::AbstractString="Parity Plot")
    lo = min(minimum(y_true), minimum(y_pred))
    hi = max(maximum(y_true), maximum(y_pred))
    plt = scatter(y_true, y_pred, alpha=0.5, ms=3, label="Points")
    plot!(plt, [lo, hi], [lo, hi], lw=2, ls=:dash, color=:black, label="45deg")
    xlabel!(plt, "Actual")
    ylabel!(plt, "Predicted")
    title!(plt, title_str)
    return plt
end
