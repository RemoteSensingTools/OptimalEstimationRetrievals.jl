# Theory

## Bayesian view (Rodgers 2000)

Given a forward model `F(x)`, measurement `y` with covariance `Sₑ`, and prior
`xₐ` with covariance `Sₐ`, the maximum-a-posteriori (MAP) state minimizes

```math
J(x) = (y - F(x))ᵀ Sₑ⁻¹ (y - F(x)) + (x - xₐ)ᵀ Sₐ⁻¹ (x - xₐ).
```

When `F(x) = Kx` is linear, the MAP estimate has the closed form

```math
\hat{x} = x_a + (Kᵀ S_ϵ⁻¹ K + S_a⁻¹)⁻¹ Kᵀ S_ϵ⁻¹ (y - K x_a).
```

The posterior covariance is `Ŝ = (Kᵀ Sₑ⁻¹ K + Sₐ⁻¹)⁻¹`, the averaging kernel
is `A = Ŝ Kᵀ Sₑ⁻¹ K`, and the gain matrix is `G = Ŝ Kᵀ Sₑ⁻¹`.

`OptimalEstimationRetrievals` exposes two numerically distinct paths for this estimator:

- [`RodgersQR`](@ref) factors the *augmented system*
  `[Sₑ^{-1/2} K; Sₐ^{-1/2}] x = [Sₑ^{-1/2}(y - K xₐ); 0]` via QR. The
  effective condition number is `√cond(KᵀSₑ⁻¹K + Sₐ⁻¹)`, half that of the
  normal-equations form.
- [`RodgersNormal`](@ref) forms the normal-equation matrix and Cholesky-factors
  it. Faster for small or well-conditioned problems but loses accuracy when
  `cond(K)` exceeds about `1/√eps()`.

## Tikhonov view

Tikhonov regularization expresses the same trade-off in non-Bayesian language:
minimize `‖y - K x‖² + α² ‖P x‖²` where `P` is a penalty operator.

| Choice of `P`            | Algorithm                          | Bayesian analogue                         |
|--------------------------|------------------------------------|-------------------------------------------|
| Identity                 | [`TikhonovL2(α)`](@ref)            | Rodgers with `Sₐ = (α²)⁻¹ I`, `xₐ = 0`    |
| 1st-order difference     | [`TikhonovSmoothness(α; order=1)`](@ref) | Smoothness prior, no closed-form `Sₐ`  |
| 2nd-order difference     | [`TikhonovSmoothness(α; order=2)`](@ref) | Curvature prior                          |

Selecting `α`:

- [`LCurve`](@ref) — corner of log‖r‖–log‖Px‖ in log–log space (Hansen).
- [`GCV`](@ref) — generalized cross-validation, minimum of
  `‖r(α)‖² / (n - tr(I_α(α)))²`.
- [`DiscrepancyPrinciple(σ)`](@ref) — smallest `α` whose residual matches the
  expected noise level (Morozov).

## Nonlinear iteration

For a nonlinear forward model the Bayesian cost is minimized by Gauss–Newton:
linearize `F` around the current iterate `xᵢ`, solve the resulting linear
Bayesian problem with Jacobian `Jᵢ = ∂F/∂x|_{xᵢ}`, and update. Convergence is
declared when Rodgers' iteration metric

```math
d_i^2 = (x_{i+1} - x_i)ᵀ Ŝ⁻¹ (x_{i+1} - x_i)
```

is small compared to the state dimension `m`. The package implements both
[`GaussNewton`](@ref) (no damping; locally convergent) and
[`LevenbergMarquardt`](@ref) (Marquardt damping `Sₐ_eff⁻¹ = Sₐ⁻¹ + λI`,
adaptive `λ`).

## Diagnostics

A converged retrieval reports several characteristic quantities:

- **Degrees of freedom for signal** `dof = tr(A)`: number of independent state
  components recovered from data (rather than prior).
- **Shannon information content** `H = -½ log₂ det(Iₘ − A)`: information gain
  (in bits) about `x` from the measurement.
- **Reduced χ²** `χ²ᵣ = rᵀ Sₑ⁻¹ r / (n − tr(A))`: should be ≈ 1 if
  `Sₑ` is correct. Using `tr(A)` rather than the raw state dimension accounts
  for partially prior-constrained variables; use
  [`measurement_degrees_of_freedom`](@ref) to inspect the denominator.

## Separable nonlinear retrievals

Many spectral models can be written as `y = K(θ)c + ε`: SIF, offsets, and
continuum coefficients are linear (`c`), while wavelength shift, stretch,
absorber scale factors, or ILS parameters are nonlinear (`θ`).
[`SeparableNonlinearProblem`](@ref) solves the linear MAP problem exactly for
every trial `θ`, then iterates only over the small nonlinear state. Its final
gain, averaging kernel, and posterior covariance come from a joint
linearization in `[c; θ]` at the accepted solution.

If `K`, `Sₐ`, and `Sₑ` remain fixed across observations, the MAP estimator is
affine in the measurement. [`prepare_fixed_gain`](@ref) stores that affine
operator so repeated retrievals require a matrix-vector multiply rather than a
new least-squares factorization.

References:
- Rodgers, C.D. (2000), *Inverse Methods for Atmospheric Sounding*.
- Hansen, P.C. (1992), *Analysis of discrete ill-posed problems by means of the L-curve*.
- Marquardt, D.W. (1963), *An algorithm for least-squares estimation of nonlinear parameters*.
