# Separable spectral retrieval

Use a separable problem when most spectral state elements are linear and only
a few are nonlinear. This example retrieves a linear amplitude and offset plus
a nonlinear decay parameter; the same pattern accommodates SIF/continuum
coefficients plus wavelength shift, H₂O, O₂, or ILS states.

```julia
using OptimalEstimationRetrievals, LinearAlgebra

t = collect(range(0.0, 4.0; length=100))
design! = function (K, θ)
    @views @. K[:, 1] = exp(-θ[1] * t)
    @views fill!(K[:, 2], 1.0)
    K
end

c_true, θ_true = [2.0, 0.15], [0.55]
K = Matrix{Float64}(undef, length(t), 2)
design!(K, θ_true)
y = K * c_true

problem = SeparableNonlinearProblem(
    design!, y,
    [1.0, 0.0], Diagonal([100.0, 100.0]),
    [0.9], Diagonal([2.0]),
    Diagonal(fill(1e-4, length(y)));
    initial=[0.35], lower=[0.1], upper=[1.5],
)
solution = solve(problem, LevenbergMarquardt())
solution.x̂ # [linear coefficients; nonlinear state]
```

Supply `nonlinear_jacobian(Jθ, θ, c)` to replace the default central
finite-difference derivative. For consecutive soundings, call
`set_initial_guess!(problem, previous_state)` to warm-start from the preceding
solution while leaving the scientifically meaningful prior mean and covariance
unchanged.
