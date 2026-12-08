# Changelog

## Unreleased

- Renamed the package and module from `OptimalEstimation` to
  `OptimalEstimationRetrievals` (same UUID) for registration in the General
  registry, where the name `OptimalEstimation` belongs to an unrelated package.
  Extensions are now `OptimalEstimationRetrievals<X>Ext`. Version reset to
  0.1.0 as the first registered release.
- Breaking: `solve_batch` takes its trial-step rule as a type,
  `line_search=BacktrackingSearch(; step_reduction, max_backtracks,
  cost_tolerance)` or `FullStepSearch()` (`batch_line_search(strategy)` maps a
  scalar strategy), replacing `strategy`, `step_reduction`, `max_backtracks`
  and `cost_tolerance`.
- Add `stopping=ResolutionStopping()` (default): a trial is accepted when its
  cost is within the floating-point resolution (`COST_RESOLUTION_MULTIPLE·eps(T)`)
  or `cost_tolerance` of the lowest cost so far, also at active bounds, and
  convergence tests the bound-projected Newton decrement of the joint solve
  over the nonlinear block, `d² = Σ_{j=p+1}^{s} (Qᵀr̃)_j² ≤ tol·s` (the linear
  block holds only the rounding of the conditional solve; this is valid because
  linear states are unbounded and re-solved conditionally at every trial, and a
  bound on a linear state would break it). When no trial moves the state (all
  rejected, or an accepted trial rounds back onto it: within
  `UNCHANGED_STATE_ULPS` ulps of each nonlinear state or, for a trial that does
  not lower the cost beyond its resolution, of `max(1, |θ|)`, so states near
  zero no longer run to the iteration limit), a stationary state below `tol`
  converges unchanged as `StopStationaryWithoutDescent` and other fits end
  `BatchNoDescent`. Fits ending `BatchIterationLimit` or `BatchNoDescent`
  return their lowest-cost state. `LegacyStopping()` keeps the previous rule.
  `solve_batch` returns the `BatchStopCriterion` of each converged fit and the
  Newton decrement (`decrement`) at the returned state.
- Accept analytic nonlinear Jacobians in `solve_batch` through
  `nonlinear_jacobian(D, G, θ, c)`; finite differences remain the default.
- Keep `solve_batch` broadcast constants in the working precision, so Float32
  device kernels load no Float64 values.
- Add fixed-gain plans for factorization-free repeated Bayesian retrievals.
- Add separable linear/nonlinear MAP retrievals with analytic or finite-
  difference nonlinear Jacobians.
- Separate nonlinear initial guesses from prior means and add state bounds.
- Add in-place warm starts for sequential sounding retrievals.
- Use `n - tr(A)` for Bayesian reduced chi-square and expose measurement-space
  degrees of freedom.
- Reuse nonlinear solver workspaces and recompute final, undamped posterior
  diagnostics at the accepted state.
- Add Aqua and opt-in JET quality checks plus fixed-gain and separable tests.
