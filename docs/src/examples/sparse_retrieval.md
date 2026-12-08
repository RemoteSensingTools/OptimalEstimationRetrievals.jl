# Sparse retrieval (L1 / LASSO)

Recover a sparse state vector from a noisy linear measurement using FISTA.

```julia
using OptimalEstimationRetrievals, LinearAlgebra, Random
Random.seed!(0)

n, m = 100, 20
K = randn(n, m)

# Ground truth has only three non-zero entries
xtrue = zeros(m)
xtrue[[2, 7, 15]] .= [1.5, -2.0, 0.8]

y = K * xtrue .+ 0.05 .* randn(n)

prob = LinearProblem(K, y)
sol  = solve(prob, L1Regularized(0.5; max_iter=2000, tol=1e-8))

# Recovered support
support = findall(>(0.05), abs.(sol.x̂))
```

Tuning the sparsity parameter `α` is problem-specific. Increase `α` to enforce
sparser solutions; decrease it for tighter fit. For automated selection, the
[L-curve](@ref LCurve) or [GCV](@ref) selectors apply to L1 conceptually but
are not implemented as drop-in selectors for this algorithm (open enhancement).

## Non-negativity constraints

If physical constraints require `x ≥ 0`, use [`NNLS`](@ref):

```julia
using NonNegLeastSquares    # activates NNLS extension
sol = solve(prob, NNLS())
```

## Bounded retrieval

For arbitrary box constraints, [`BoxConstrained`](@ref):

```julia
using JuMP, OSQP    # activate BoxConstrained extension
sol = solve(prob, BoxConstrained(-1.0, 1.0))
```
