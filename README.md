# OptimalEstimationRetrievals.jl

Julian-style inverse-problem solvers with multiple dispatch: pick a problem,
pick an algorithm, call `solve`.

- **Linear**: plain LSQ, weighted LSQ, Tikhonov (L2 + smoothness), NNLS,
  bounded, L1 / LASSO.
- **Bayesian linear (Rodgers)**: QR-stable and normal-equation forms with full
  posterior diagnostics (averaging kernel, gain matrix, DOFs, Shannon info).
- **Nonlinear**: Gauss–Newton, safeguarded Gauss–Newton, and
  Levenberg–Marquardt iteration around
  user-supplied or AD-computed Jacobians, with an initial guess independent of
  the prior mean and optional state bounds.
- **Separable retrievals**: exact linear coefficient solve nested inside a
  small nonlinear solve—useful for spectra with linear continuum/SIF terms and
  nonlinear wavelength, absorber, or instrument states.
- **Fixed systems**: precompute a gain matrix once and apply it without a
  factorization for large batches sharing `K`, `Sₐ`, and `Sₑ`.
- **Regularization-parameter selection**: L-curve, GCV, discrepancy principle.

Designed for repeated solves with pre-allocated workspaces — minimal
allocations in hot loops.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/RemoteSensingTools/OptimalEstimationRetrievals.jl")
```

## Linear Bayesian example (10 lines)

```julia
using OptimalEstimationRetrievals, LinearAlgebra
n, m = 200, 8
K, y, xₐ = randn(n, m), randn(n), zeros(m)
Sₐ, Sₑ   = Diagonal(fill(1.0, m)), Diagonal(fill(0.05^2, n))
prob = BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)
sol  = solve(prob, RodgersQR())
@show sol.x̂                           # state
@show degrees_of_freedom(sol)         # tr(A)
@show measurement_degrees_of_freedom(sol) # n - tr(A)
@show information_content(sol)        # bits
```

## Nonlinear example

```julia
F!(out, x) = (@. out = x[1] * exp(-x[2] * t); out)
prob = NonlinearProblem(F!, y, xₐ, Sₐ, Sₑ;
    jacobian=FiniteDiffJacobian(), initial=x₀, lower=lo, upper=hi)
sol  = solve(prob, LevenbergMarquardt())
```

For a fixed linear retrieval, `plan = prepare_fixed_gain(prob)` performs the
factorization once; subsequent `solve!(solution, plan, y)` calls only apply the
stored gain and recompute residual diagnostics.

## Batched separable retrievals

`solve_batch` fits one independent spectrum per column. Supply measurement
and prior standard deviations. An infinite prior deviation leaves a parameter
free. The design callback fills a channel × coefficient × sounding array from
the current nonlinear parameters. With CUDA loaded, pass CUDA arrays and
implement the callback using GPU operations. Fits, posterior covariance,
averaging kernels, and per-sounding status remain on the device.

```julia
fit = solve_batch(design!, radiance, noise, coefficient_mean, coefficient_sigma,
                  nonlinear_mean, nonlinear_sigma; lower, upper, steps)
good = fit.status .== OptimalEstimationRetrievals.BatchConverged
```

`steps` specifies finite-difference increments in each parameter's own units.
Alternatively, `nonlinear_jacobian(D, G, θ, c)` fills the design and, in the
same pass, `G[:,k,b]`, the derivative of the model `D*c` (plus any affine
offset) with respect to `θ[k,b]` at fixed coefficients `c`. The solver then
evaluates no difference probes. Supply one of `steps` and `nonlinear_jacobian`.
`line_search` (`BacktrackingSearch()` or `FullStepSearch()`) and `stopping`
(`ResolutionStopping()` or `LegacyStopping()`) are types; `fit.criterion`
records which criterion ended each converged fit, and `fit.decrement` the
Newton decrement at the returned state. `ResolutionStopping` accepts trials
against the lowest cost so far plus its floating-point resolution and
converges when the bound-projected Newton decrement of the joint solve,
`d² = Σ_{j=p+1}^{s} (Qᵀr̃)_j²` over the nonlinear block only (`p` linear of `s`
states), satisfies `d² ≤ tol·s`; the linear block is left out because it holds
only the rounding of the conditional linear solve, which in Float32 can exceed
the threshold at the optimum. Omitting it is valid because the linear states
are unbounded and re-solved conditionally at every trial, so their block is
zero at every evaluated state; a bound on a linear state would break this and
need the full decrement. When no trial moves the state (an accepted trial
counts as unmoved when every nonlinear state changes by at most
`UNCHANGED_STATE_ULPS` ulps of itself or, if the trial did not lower the cost
beyond its resolution, of `max(1, |θ|)`, so states near zero are compared
with absolute rounding), a
stationary state below that tolerance converges as
`StopStationaryWithoutDescent`, and otherwise the fit ends `BatchNoDescent`.
Unconverged fits return their lowest-cost state. The criteria are solver
diagnostics: all converged classes are equally converged.
The solver uses an augmented QR factorization and exact conditional linear
fits at each nonlinear state. Nonfinite observations and invalid measurement
uncertainties are masked independently per sounding. Rank failure is reported
for the individual fit. Run `test/test_batch_cuda.jl` in a GPU-enabled Julia
environment to check CPU/CUDA results against an analytical posterior.

For full documentation and examples, see [the docs](https://remotesensingtools.github.io/OptimalEstimationRetrievals.jl).
