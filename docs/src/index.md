# OptimalEstimationRetrievals.jl

A Julia package for linear and nonlinear inverse problems built around multiple
dispatch. Choose a problem type, an algorithm, and call `solve`.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/RemoteSensingTools/OptimalEstimationRetrievals.jl")
```

## Quick start — linear Bayesian retrieval

```julia
using OptimalEstimationRetrievals, LinearAlgebra

n, m = 200, 8
K   = randn(n, m)
y   = K * randn(m) .+ 0.05 .* randn(n)
xₐ  = zeros(m)
Sₐ  = Diagonal(fill(1.0, m))
Sₑ  = Diagonal(fill(0.05^2, n))

prob = BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)
sol  = solve(prob, RodgersQR())

# Inspect the retrieval
sol.x̂                       # state estimate
sol.Ŝ                       # posterior covariance
degrees_of_freedom(sol)    # tr(A)
information_content(sol)   # Shannon info in bits
measurement_degrees_of_freedom(sol) # n - tr(A)
```

## Quick start — nonlinear retrieval

```julia
F!(out, x) = (@. out = x[1] * exp(-x[2] * t); out)
prob = NonlinearProblem(F!, y, xₐ, Sₐ, Sₑ;
    jacobian=FiniteDiffJacobian(), initial=x₀, lower=lo, upper=hi)
sol  = solve(prob, LevenbergMarquardt())
```

## Solver families

| Problem type             | Algorithm                                |
|--------------------------|------------------------------------------|
| `LinearProblem`          | Plain LSQ, `TikhonovL2`, `TikhonovSmoothness`, `NNLS`, `BoxConstrained`, `L1Regularized` |
| `BayesianLinearProblem`  | `RodgersQR`, `RodgersNormal`             |
| `NonlinearProblem`       | `GaussNewton`, `LevenbergMarquardt`      |
| `SeparableNonlinearProblem` | `GaussNewton`, `SafeguardedGaussNewton`, `LevenbergMarquardt` |

See [Algorithms](algorithms.md) for details on each.

## Efficiency: workspaces

For loops over many similar problems, pre-allocate a workspace:

```julia
ws  = allocate_workspace(prob, RodgersQR())
sol = InverseSolution(prob)
for k in 1:1000
    # mutate prob.y in place from new measurements …
    solve!(sol, prob, RodgersQR(), ws)
end
```

When the system matrix and covariances are fixed, prepare a gain once:

```julia
plan = prepare_fixed_gain(prob)
sol = InverseSolution(prob)
for y in measurements
    solve!(sol, plan, y)
end
```
