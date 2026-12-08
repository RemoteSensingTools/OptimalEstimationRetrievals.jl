# Linear retrieval

A walkthrough of a simple Bayesian linear retrieval using `RodgersQR`.

```julia
using OptimalEstimationRetrievals, LinearAlgebra, Random
Random.seed!(0)

# Synthetic problem: 200 measurements, 8 state parameters
n, m = 200, 8
K     = randn(n, m)
xtrue = randn(m)
σ     = 0.05
y     = K * xtrue .+ σ .* randn(n)

# Prior — zero mean, unit variance
xₐ = zeros(m)
Sₐ = Diagonal(fill(1.0, m))
Sₑ = Diagonal(fill(σ^2, n))

# Solve
prob = BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)
sol  = solve(prob, RodgersQR())
```

Inspect the result:

```julia
sol             # pretty-printed summary
sol.x̂           # retrieved state
sol.Ŝ           # posterior covariance
sol.A           # averaging kernel
sol.G           # gain matrix
```

Compare with the analytical Bayesian estimator:

```julia
M = K' * (Sₑ \ K) + inv(Sₐ)
x_ref = xₐ + M \ (K' * (Sₑ \ (y - K * xₐ)))
@assert isapprox(sol.x̂, x_ref; rtol=1e-9)
```

For repeated solves with the same shape (e.g., batch retrievals over a satellite
swath), pre-allocate the workspace:

```julia
ws = allocate_workspace(prob, RodgersQR())
for k in 1:1_000
    prob.y .= ... # new measurement vector
    solve!(sol, prob, RodgersQR(), ws)
    # consume sol.x̂, sol.Ŝ
end
```
