# OptimalEstimation.jl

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
Pkg.add(url="https://github.com/RemoteSensingTools/OptimalEstimation.jl")
```

## Linear Bayesian example (10 lines)

```julia
using OptimalEstimation, LinearAlgebra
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
good = fit.status .== OptimalEstimation.BatchConverged
```

`steps` specifies finite-difference increments in each parameter's own units.
The solver uses an augmented QR factorization and exact conditional linear
fits at each nonlinear state. Nonfinite observations and invalid measurement
uncertainties are masked independently per sounding. Rank failure is reported
for the individual fit. Run `test/test_batch_cuda.jl` in a GPU-enabled Julia
environment to check CPU/CUDA results against an analytical posterior.

For full documentation and examples, see [the docs](https://remotesensingtools.github.io/OptimalEstimation.jl).
