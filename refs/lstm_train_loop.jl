using Flux
using Random
using Statistics

struct SimpleLSTMRegressor
    lstm::Flux.LSTMCell
    dropout::Dropout
    output::Dense
end

Flux.@layer SimpleLSTMRegressor

function SimpleLSTMRegressor(input_dim::Integer, hidden_dim::Integer; dropout=0.3)
    return SimpleLSTMRegressor(
        Flux.LSTMCell(input_dim => hidden_dim),
        Dropout(dropout),
        Dense(hidden_dim => 1),
    )
end

function (m::SimpleLSTMRegressor)(x_seq)
    L, _, batch = size(x_seq)
    hdim = size(m.lstm.Wh, 2)
    h = zeros(Float32, hdim, batch)
    c = zeros(Float32, hdim, batch)
    for t in 1:L
        x_t = x_seq[t, :, :]
        _, (h, c) = m.lstm(x_t, (h, c))
    end
    return m.output(m.dropout(h))
end

"""
    train_lstm!(model, X_train_seq, y_train, X_val_seq, y_val; epochs=50, batch_size=64, lr=1e-3)

Sequence inputs must be L x n_features x n_samples.
"""
function train_lstm!(model, X_train_seq, y_train, X_val_seq, y_val; epochs::Integer=50, batch_size::Integer=64, lr::Real=1e-3, seed::Integer=42)
    Random.seed!(seed)
    opt = Flux.setup(Adam(lr), model)
    loss(m, x, y) = Flux.mse(m(x), reshape(y, 1, :))

    n = size(X_train_seq, 3)
    history = Dict(:train_mse => Float64[], :val_mse => Float64[])

    for _ in 1:epochs
        idx = randperm(n)
        Flux.trainmode!(model)
        for s in 1:batch_size:n
            e = min(s + batch_size - 1, n)
            b = idx[s:e]
            xb = X_train_seq[:, :, b]
            yb = y_train[b]
            _, grads = Flux.withgradient(m -> loss(m, xb, yb), model)
            Flux.update!(opt, model, grads[1])
        end

        Flux.testmode!(model)
        push!(history[:train_mse], loss(model, X_train_seq, y_train))
        push!(history[:val_mse], loss(model, X_val_seq, y_val))
    end

    Flux.testmode!(model)
    return history
end
