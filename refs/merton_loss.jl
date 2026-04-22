using Flux
using Statistics

"""
    to_position(raw_output; cap=1.0)

Maps unconstrained network output to a bounded trading fraction in [-cap, cap].
"""
function to_position(raw_output; cap::Real=1.0)
    cap > 0 || error("cap must be > 0")
    return cap .* tanh.(raw_output)
end

"""
    merton_growth_loss(position, realized_return; leverage_penalty=0.0)

Decision-aligned objective: maximize average strategy return
E[position_t * realized_return_t] while optionally penalizing large positions.
Returned value is a loss (lower is better).
"""
function merton_growth_loss(position, realized_return; leverage_penalty::Real=0.0)
    leverage_penalty >= 0 || error("leverage_penalty must be >= 0")
    pnl = position .* realized_return
    return -mean(pnl) + leverage_penalty * mean(position .^ 2)
end

"""
    negative_sharpe_loss(position, realized_return; eps=1e-8, leverage_penalty=0.0)

Sharpe-oriented objective for end-to-end training.
"""
function negative_sharpe_loss(position, realized_return; eps::Real=1e-8, leverage_penalty::Real=0.0)
    leverage_penalty >= 0 || error("leverage_penalty must be >= 0")
    pnl = position .* realized_return
    sharpe = mean(pnl) / (std(pnl) + eps)
    return -sharpe + leverage_penalty * mean(position .^ 2)
end

"""
    merton_loss_fn(; mode=:growth, cap=1.0, leverage_penalty=0.0)

Flux-ready loss closure where model outputs raw logits and targets are realized returns.
"""
function merton_loss_fn(; mode::Symbol=:growth, cap::Real=1.0, leverage_penalty::Real=0.0)
    if mode == :growth
        return (raw_output, realized_return) -> begin
            pos = to_position(raw_output; cap=cap)
            merton_growth_loss(pos, realized_return; leverage_penalty=leverage_penalty)
        end
    elseif mode == :sharpe
        return (raw_output, realized_return) -> begin
            pos = to_position(raw_output; cap=cap)
            negative_sharpe_loss(pos, realized_return; leverage_penalty=leverage_penalty)
        end
    else
        error("mode must be :growth or :sharpe")
    end
end
