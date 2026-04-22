using Flux
using Random
using Statistics

"""
    build_mlp(input_dim; hidden=[64, 32], dropout=0.2)

MLP for tabular time-series windows.
Input expected as n_features x n_samples in Flux style.
"""
function build_mlp(input_dim::Integer; hidden=[64, 32], dropout::Real=0.2)
    layers = Any[]
    prev = input_dim
    for h in hidden
        push!(layers, Dense(prev => h, relu))
        push!(layers, Dropout(dropout))
        prev = h
    end
    push!(layers, Dense(prev => 1))
    return Chain(layers...)
end

"""
    train_mlp!(model, X_train, y_train, X_val, y_val; epochs=50, batch_size=64, lr=1e-3)

Returns history dict with :train_mse and :val_mse.
"""
function train_mlp!(model, X_train, y_train, X_val, y_val; epochs::Integer=50, batch_size::Integer=64, lr::Real=1e-3, seed::Integer=42)
    Random.seed!(seed)
    opt = Flux.setup(Adam(lr), model)
    loss(m, x, y) = Flux.mse(m(x), reshape(y, 1, :))

    n = size(X_train, 2)
    history = Dict(:train_mse => Float64[], :val_mse => Float64[])

    for _ in 1:epochs
        idx = randperm(n)
        for s in 1:batch_size:n
            e = min(s + batch_size - 1, n)
            b = idx[s:e]
            xb = X_train[:, b]
            yb = y_train[b]
            _, grads = Flux.withgradient(m -> loss(m, xb, yb), model)
            Flux.update!(opt, model, grads[1])
        end

        Flux.testmode!(model)
        push!(history[:train_mse], loss(model, X_train, y_train))
        push!(history[:val_mse], loss(model, X_val, y_val))
        Flux.trainmode!(model)
    end

    Flux.testmode!(model)
    return history
end
