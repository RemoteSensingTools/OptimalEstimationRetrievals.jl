# Nonlinear profile retrieval

Fitting a two-parameter exponential decay `F(x) = x₁ exp(−x₂ t)` with Gauss–Newton
and Levenberg–Marquardt.

```julia
using OptimalEstimationRetrievals, LinearAlgebra, Random
Random.seed!(0)

t = collect(range(0.0, 5.0; length=80))
F!(out, x) = (@. out = x[1] * exp(-x[2] * t); out)

xtrue = [2.0, 0.5]
σ_y   = 0.02
y = zeros(length(t)); F!(y, xtrue); y .+= σ_y .* randn(length(t))

xₐ = [1.0, 1.0]
Sₐ = Diagonal([10.0, 10.0])
Sₑ = Diagonal(fill(σ_y^2, length(t)))
```

## Gauss–Newton with analytical Jacobian

```julia
function jac!(J, x)
    @inbounds for i in eachindex(t)
        e = exp(-x[2] * t[i])
        J[i, 1] = e
        J[i, 2] = -x[1] * t[i] * e
    end
end
jac = AnalyticJacobian(jac!)

prob = NonlinearProblem(F!, y, xₐ, Sₐ, Sₑ; jacobian=jac)
sol  = solve(prob, GaussNewton(; tol=1e-4))
```

## Same problem with `ForwardDiff`

```julia
using ForwardDiff   # activates ForwardDiffJacobian
prob = NonlinearProblem(F!, y, xₐ, Sₐ, Sₑ; jacobian=ForwardDiffJacobian())
sol  = solve(prob, GaussNewton())
```

## Robust starts with Levenberg–Marquardt

For initial guesses far from the truth, GN can diverge — use LM:

```julia
xₐ_bad = [0.3, 2.0]
prob = NonlinearProblem(F!, y, xₐ_bad, Sₐ, Sₑ; jacobian=jac)
sol  = solve(prob, LevenbergMarquardt(; λ_init=1e-2, max_iter=80))
```

The `convergence_history` field records the Rodgers `dᵢ²` metric per iteration,
useful for diagnosing convergence behaviour.
