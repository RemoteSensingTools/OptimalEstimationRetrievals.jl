"""
    AbstractSolverAlgorithm

Supertype for inverse-problem solver algorithms. Concrete subtypes select the
mathematical strategy (Rodgers / Tikhonov / constrained / sparsity-promoting);
`solve(problem, algorithm)` dispatches on the pair.
"""
abstract type AbstractSolverAlgorithm end

"""
    AbstractRegParamSelector

Strategies for choosing the regularization parameter α in Tikhonov-family
solvers. See [`FixedAlpha`](@ref), [`LCurve`](@ref), [`GCV`](@ref),
[`DiscrepancyPrinciple`](@ref).
"""
abstract type AbstractRegParamSelector end

"""
    FixedAlpha(α)

Use the supplied scalar `α` directly as the regularization parameter.
"""
struct FixedAlpha{T<:Real} <: AbstractRegParamSelector
    α::T
end

"""
    LCurve(; n=30, range=(1e-8, 1e2))

Choose α by the corner of the L-curve — log–log plot of residual norm vs
solution-seminorm. Sweeps `n` log-spaced α values over `range`.
"""
Base.@kwdef struct LCurve <: AbstractRegParamSelector
    n::Int = 30
    range::Tuple{Float64,Float64} = (1.0e-8, 1.0e2)
end

"""
    GCV(; n=30, range=(1e-8, 1e2))

Choose α by minimizing Generalized Cross-Validation, ``‖r(α)‖² / (1 - tr(I_α))²``.
"""
Base.@kwdef struct GCV <: AbstractRegParamSelector
    n::Int = 30
    range::Tuple{Float64,Float64} = (1.0e-8, 1.0e2)
end

"""
    DiscrepancyPrinciple(σ)

Choose the smallest α whose residual norm matches the expected noise level
`σ √n` (Morozov discrepancy principle).
"""
struct DiscrepancyPrinciple{T<:Real} <: AbstractRegParamSelector
    σ::T
end

# ---------------------------------------------------------------------------
# Algorithms
# ---------------------------------------------------------------------------

"""
    RodgersQR()

Solve the Bayesian linear problem via QR factorization of the augmented system

```math
\\begin{pmatrix} S_ϵ^{-1/2} K \\\\ S_a^{-1/2} \\end{pmatrix} Δx =
\\begin{pmatrix} S_ϵ^{-1/2}(y - K xₐ) \\\\ 0 \\end{pmatrix}
```

Numerically stable for ill-conditioned `K`. Reference: Rodgers (2000), eq. 5.43.
"""
struct RodgersQR <: AbstractSolverAlgorithm end

"""
    RodgersNormal()

Solve the Bayesian linear problem in normal-equation form

```math
Δx̂ = (KᵀSₑ⁻¹K + Sₐ⁻¹)⁻¹ KᵀSₑ⁻¹ (y - Kxₐ).
```

Faster than [`RodgersQR`](@ref) for small problems but loses accuracy when
`cond(K)` is large. Reference: Rodgers (2000), eq. 4.5.
"""
struct RodgersNormal <: AbstractSolverAlgorithm end

"""
    TikhonovL2(α; xₐ=nothing)

Zeroth-order Tikhonov regularization: minimize
``‖y - Kx‖² + α² ‖x - xₐ‖²`` (with `xₐ = 0` if unspecified). `α` may be a
scalar or an [`AbstractRegParamSelector`](@ref).
"""
struct TikhonovL2{A,XT} <: AbstractSolverAlgorithm
    α::A
    xₐ::XT
end
TikhonovL2(α::Real; xₐ=nothing) = TikhonovL2(FixedAlpha(float(α)), xₐ)
TikhonovL2(α::AbstractRegParamSelector; xₐ=nothing) = TikhonovL2(α, xₐ)

"""
    TikhonovSmoothness(α; order=2)

Smoothness-regularized least squares: minimize ``‖y - Kx‖² + α² ‖L_k x‖²``,
where `L_k` is the `k`-th-order finite-difference operator (`order` ∈ {1, 2}).
`α` may be a scalar or an [`AbstractRegParamSelector`](@ref).
"""
struct TikhonovSmoothness{A} <: AbstractSolverAlgorithm
    α::A
    order::Int
    function TikhonovSmoothness(α::AbstractRegParamSelector, order::Int)
        order ∈ (1, 2) || throw(ArgumentError("order must be 1 or 2, got $order"))
        new{typeof(α)}(α, order)
    end
end
TikhonovSmoothness(α::Real; order::Int=2) =
    TikhonovSmoothness(FixedAlpha(float(α)), order)
TikhonovSmoothness(α::AbstractRegParamSelector; order::Int=2) =
    TikhonovSmoothness(α, order)

"""
    NNLS()

Non-negative least squares: minimize ``‖y - Kx‖²`` subject to `x ≥ 0`.
Requires `NonNegLeastSquares.jl` to be loaded (package extension).
"""
struct NNLS <: AbstractSolverAlgorithm end

"""
    BoxConstrained(lo, hi)

Bounded least squares: minimize ``‖y - Kx‖²`` subject to `lo .≤ x .≤ hi`.
Requires `JuMP.jl` and an LP/QP solver (e.g. `OSQP.jl`) to be loaded.
"""
struct BoxConstrained{L,H} <: AbstractSolverAlgorithm
    lo::L
    hi::H
end

"""
    L1Regularized(α; max_iter=500, tol=1e-8)

LASSO-type sparsity-promoting solve: minimize ``½‖y - Kx‖² + α‖x‖₁`` via FISTA.
Requires `ProximalOperators.jl` to be loaded (package extension).
"""
Base.@kwdef struct L1Regularized{T<:Real} <: AbstractSolverAlgorithm
    α::T
    max_iter::Int = 500
    tol::Float64 = 1.0e-8
end
L1Regularized(α::Real; kwargs...) = L1Regularized(; α=float(α), kwargs...)

# ---------------------------------------------------------------------------
# Nonlinear iteration strategies
# ---------------------------------------------------------------------------

"""
    AbstractNonlinearStrategy

Iteration strategies for nonlinear inverse problems. See [`GaussNewton`](@ref),
[`SafeguardedGaussNewton`](@ref), and [`LevenbergMarquardt`](@ref).
"""
abstract type AbstractNonlinearStrategy end

"""
    GaussNewton(; max_iter=20, tol=1e-2)

Gauss–Newton iteration. Convergence test uses Rodgers' `d_i² = δxᵀ Ŝ⁻¹ δx ≪ m`
criterion (`tol` is the threshold relative to the state dimension).
"""
Base.@kwdef struct GaussNewton <: AbstractNonlinearStrategy
    max_iter::Int = 20
    tol::Float64 = 1.0e-2
end

"""
    SafeguardedGaussNewton(; max_iter=20, tol=1e-2,
                            step_reduction=0.5, max_backtracks=8,
                            cost_tolerance=1e-6)

Gauss–Newton iteration with monotone backtracking for separable nonlinear
problems. The full Gauss–Newton step is tried first. If it raises the total
MAP cost, the step is shortened geometrically until the cost falls or
`max_backtracks` is exhausted. Warm, nearly linear retrievals therefore pay
no damping penalty, while difficult soundings cannot accept a divergent
full step.
"""
Base.@kwdef struct SafeguardedGaussNewton <: AbstractNonlinearStrategy
    max_iter::Int = 20
    tol::Float64 = 1.0e-2
    step_reduction::Float64 = 0.5
    max_backtracks::Int = 8
    cost_tolerance::Float64 = 1.0e-6
end

"""
    LevenbergMarquardt(; max_iter=30, tol=1e-2, λ_init=1e-3, λ_up=10.0, λ_down=0.1)

Levenberg–Marquardt damping with adaptive `λ` (Marquardt, 1963). After each
step, `λ ← λ_up·λ` if χ² increased, else `λ ← λ_down·λ`.
"""
Base.@kwdef struct LevenbergMarquardt <: AbstractNonlinearStrategy
    max_iter::Int = 30
    tol::Float64 = 1.0e-2
    λ_init::Float64 = 1.0e-3
    λ_up::Float64 = 10.0
    λ_down::Float64 = 0.1
end
