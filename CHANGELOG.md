# Changelog

## Unreleased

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
