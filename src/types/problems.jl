"""
    AbstractInverseProblem

Supertype for all inverse problems solved by `solve` / `solve!`.
"""
abstract type AbstractInverseProblem end

"""
    LinearProblem(K, y; Sₑ=nothing)

Plain linear inverse problem ``K x = y``. When `Sₑ` is provided, becomes a
weighted least-squares problem minimizing ``(y - Kx)ᵀ Sₑ⁻¹ (y - Kx)``.

`Sₑ` may be a `Diagonal`, `Symmetric`, or general matrix — solvers dispatch on
its type for fast paths.
"""
struct LinearProblem{T,KT<:AbstractMatrix{T},YT<:AbstractVector{T},ST} <: AbstractInverseProblem
    K::KT
    y::YT
    Sₑ::ST
end

LinearProblem(K::AbstractMatrix{T}, y::AbstractVector{T}; Sₑ=nothing) where {T} =
    LinearProblem{T,typeof(K),typeof(y),typeof(Sₑ)}(K, y, Sₑ)

"""
    BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)

Rodgers-style linear Bayesian inverse problem. The retrieved state minimizes

```math
J(x) = (y - K x)ᵀ Sₑ⁻¹ (y - K x) + (x - xₐ)ᵀ Sₐ⁻¹ (x - xₐ)
```

`K` may include the linearization point such that `y` here means the residual
`y_obs - F(xₐ)` if used inside a nonlinear iteration (see [`NonlinearProblem`](@ref)).
"""
struct BayesianLinearProblem{T,KT<:AbstractMatrix{T},YT<:AbstractVector{T},
                              XT<:AbstractVector{T},SaT,SeT} <: AbstractInverseProblem
    K::KT
    y::YT
    xₐ::XT
    Sₐ::SaT
    Sₑ::SeT
    function BayesianLinearProblem{T,KT,YT,XT,SaT,SeT}(K, y, xₐ, Sₐ, Sₑ) where {
            T,KT<:AbstractMatrix{T},YT<:AbstractVector{T},XT<:AbstractVector{T},SaT,SeT}
        size(K, 1) == length(y) ||
            throw(DimensionMismatch("K has $(size(K,1)) rows, y has length $(length(y))"))
        size(K, 2) == length(xₐ) ||
            throw(DimensionMismatch("K has $(size(K,2)) cols, xₐ has length $(length(xₐ))"))
        new{T,KT,YT,XT,SaT,SeT}(K, y, xₐ, Sₐ, Sₑ)
    end
end

BayesianLinearProblem(K::AbstractMatrix{T}, y::AbstractVector{T},
                       xₐ::AbstractVector{T}, Sₐ, Sₑ) where {T} =
    BayesianLinearProblem{T,typeof(K),typeof(y),typeof(xₐ),typeof(Sₐ),typeof(Sₑ)}(K, y, xₐ, Sₐ, Sₑ)

"""
    NonlinearProblem(F, y, xₐ, Sₐ, Sₑ; jacobian=FiniteDiffJacobian())

Nonlinear Bayesian inverse problem with forward model `F(x) -> ŷ` of length
`length(y)`. The retrieval iteratively linearizes `F` around the current iterate.

`jacobian` controls how the Jacobian `∂F/∂x` is obtained; see
[`AbstractJacobianMethod`](@ref).
"""
struct NonlinearProblem{T,FT,JT,YT<:AbstractVector{T},XT<:AbstractVector{T},SaT,SeT} <: AbstractInverseProblem
    F::FT
    y::YT
    xₐ::XT
    Sₐ::SaT
    Sₑ::SeT
    jacobian::JT
end

function NonlinearProblem(F, y::AbstractVector{T}, xₐ::AbstractVector{T},
                           Sₐ, Sₑ; jacobian=FiniteDiffJacobian()) where {T}
    NonlinearProblem{T,typeof(F),typeof(jacobian),typeof(y),typeof(xₐ),
                     typeof(Sₐ),typeof(Sₑ)}(F, y, xₐ, Sₐ, Sₑ, jacobian)
end

state_length(prob::LinearProblem) = size(prob.K, 2)
state_length(prob::BayesianLinearProblem) = length(prob.xₐ)
state_length(prob::NonlinearProblem) = length(prob.xₐ)

measurement_length(prob::AbstractInverseProblem) = length(prob.y)
