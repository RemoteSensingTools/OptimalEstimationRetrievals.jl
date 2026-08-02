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
    NonlinearProblem(
        F,
        y,
        xₐ,
        Sₐ,
        Sₑ;
        jacobian=FiniteDiffJacobian(),
        initial=xₐ,
        lower=nothing,
        upper=nothing,
    )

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
    x₀::Vector{T}
    lower::Vector{T}
    upper::Vector{T}
end

"""
    SeparableNonlinearProblem(
        design!,
        y,
        linear_prior,
        linear_covariance,
        nonlinear_prior,
        nonlinear_covariance,
        measurement_covariance;
        nonlinear_jacobian=nothing,
        initial=nonlinear_prior,
        lower=nothing,
        upper=nothing,
        finite_difference_step=cbrt(eps(T)),
    )

Bayesian inverse problem whose forward model is linear in coefficients `c`
and nonlinear in a smaller state `θ`:

```math
y = K(θ)c + ε.
```

`design!(K, θ)` fills the measurement-by-linear-state design matrix. An
optional `nonlinear_jacobian(Jθ, θ, c)` fills `∂(K(θ)c)/∂θ`; when omitted, the
derivative is evaluated by central differences while the linear coefficients
remain fixed. Linear coefficients are solved exactly at every nonlinear
iterate.
"""
struct SeparableNonlinearProblem{
    T,
    DT,
    NJT,
    YT<:AbstractVector{T},
    LXT<:AbstractVector{T},
    NXT<:AbstractVector{T},
    LST,
    NST,
    SeT,
} <: AbstractInverseProblem
    design!::DT
    nonlinear_jacobian::NJT
    y::YT
    linear_prior::LXT
    linear_covariance::LST
    nonlinear_prior::NXT
    nonlinear_covariance::NST
    Sₑ::SeT
    nonlinear_initial::Vector{T}
    lower::Vector{T}
    upper::Vector{T}
    finite_difference_step::T
end

function SeparableNonlinearProblem(
    design!,
    y::AbstractVector{T},
    linear_prior::AbstractVector{T},
    linear_covariance,
    nonlinear_prior::AbstractVector{T},
    nonlinear_covariance,
    measurement_covariance;
    nonlinear_jacobian=nothing,
    initial=nonlinear_prior,
    lower=nothing,
    upper=nothing,
    finite_difference_step=cbrt(eps(T)),
) where {T}
    q = length(nonlinear_prior)
    nonlinear_initial = _state_values(initial, q, T, "initial")
    lo = lower === nothing ? fill(T(-Inf), q) :
         _state_values(lower, q, T, "lower")
    hi = upper === nothing ? fill(T(Inf), q) :
         _state_values(upper, q, T, "upper")
    all(lo .<= hi) || throw(ArgumentError(
        "every lower nonlinear-state bound must not exceed its upper bound",
    ))
    all((lo .<= nonlinear_initial) .& (nonlinear_initial .<= hi)) ||
        throw(ArgumentError(
            "initial nonlinear state must lie inside the supplied bounds",
        ))
    step = T(finite_difference_step)
    isfinite(step) && step > zero(T) || throw(ArgumentError(
        "finite_difference_step must be finite and positive",
    ))
    return SeparableNonlinearProblem{
        T,
        typeof(design!),
        typeof(nonlinear_jacobian),
        typeof(y),
        typeof(linear_prior),
        typeof(nonlinear_prior),
        typeof(linear_covariance),
        typeof(nonlinear_covariance),
        typeof(measurement_covariance),
    }(
        design!,
        nonlinear_jacobian,
        y,
        linear_prior,
        linear_covariance,
        nonlinear_prior,
        nonlinear_covariance,
        measurement_covariance,
        nonlinear_initial,
        lo,
        hi,
        step,
    )
end

function NonlinearProblem(F, y::AbstractVector{T}, xₐ::AbstractVector{T},
                           Sₐ, Sₑ;
                           jacobian=FiniteDiffJacobian(),
                           initial=xₐ,
                           lower=nothing,
                           upper=nothing) where {T}
    m = length(xₐ)
    x₀ = _state_values(initial, m, T, "initial")
    lo = lower === nothing ? fill(T(-Inf), m) :
         _state_values(lower, m, T, "lower")
    hi = upper === nothing ? fill(T(Inf), m) :
         _state_values(upper, m, T, "upper")
    all(lo .<= hi) || throw(ArgumentError(
        "every lower state bound must be less than or equal to its upper bound",
    ))
    all((lo .<= x₀) .& (x₀ .<= hi)) || throw(ArgumentError(
        "initial state must lie inside the supplied bounds",
    ))
    NonlinearProblem{T,typeof(F),typeof(jacobian),typeof(y),typeof(xₐ),
                     typeof(Sₐ),typeof(Sₑ)}(
        F, y, xₐ, Sₐ, Sₑ, jacobian, x₀, lo, hi,
    )
end

function _state_values(value::Real, m::Integer, ::Type{T}, name) where {T}
    return fill(T(value), m)
end

function _state_values(value::AbstractVector, m::Integer, ::Type{T}, name) where {T}
    length(value) == m || throw(DimensionMismatch(
        "$name has length $(length(value)); expected $m",
    ))
    return T.(value)
end

"""
    set_initial_guess!(problem, values)

Update a nonlinear problem's starting point in place without changing its
prior mean or covariance. This is intended for sequential retrievals where the
preceding sounding supplies a warm start but must not become a scientific
prior. Bounds are checked before the stored initial state is changed.
"""
function set_initial_guess!(prob::NonlinearProblem, values)
    _set_initial_guess!(prob.x₀, prob.lower, prob.upper, values)
    return prob
end

function set_initial_guess!(prob::SeparableNonlinearProblem, values)
    _set_initial_guess!(
        prob.nonlinear_initial,
        prob.lower,
        prob.upper,
        values,
    )
    return prob
end

function _set_initial_guess!(destination, lower, upper, value::Real)
    converted = eltype(destination)(value)
    @inbounds for index in eachindex(destination)
        lower[index] <= converted <= upper[index] || throw(ArgumentError(
            "initial state lies outside the supplied bounds",
        ))
    end
    fill!(destination, converted)
    return destination
end

function _set_initial_guess!(destination, lower, upper, values::AbstractVector)
    length(values) == length(destination) || throw(DimensionMismatch(
        "initial has length $(length(values)); expected $(length(destination))",
    ))
    @inbounds for index in eachindex(destination, values)
        value = eltype(destination)(values[index])
        lower[index] <= value <= upper[index] || throw(ArgumentError(
            "initial state element $index lies outside its bounds",
        ))
    end
    @inbounds for index in eachindex(destination, values)
        destination[index] = values[index]
    end
    return destination
end

state_length(prob::LinearProblem) = size(prob.K, 2)
state_length(prob::BayesianLinearProblem) = length(prob.xₐ)
state_length(prob::NonlinearProblem) = length(prob.xₐ)
state_length(prob::SeparableNonlinearProblem) =
    length(prob.linear_prior) + length(prob.nonlinear_prior)

measurement_length(prob::AbstractInverseProblem) = length(prob.y)
