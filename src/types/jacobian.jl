"""
    AbstractJacobianMethod

Strategy for computing the Jacobian `∂F/∂x` in nonlinear retrievals.
Implementations: [`AnalyticJacobian`](@ref), [`FiniteDiffJacobian`](@ref),
and `ForwardDiffJacobian` (loaded via package extension).
"""
abstract type AbstractJacobianMethod end

"""
    AnalyticJacobian(J!)

User-supplied Jacobian. `J!` must be a function `J!(Jbuf, x)` writing the
`length(y) × length(x)` Jacobian into the preallocated buffer `Jbuf`.
"""
struct AnalyticJacobian{F} <: AbstractJacobianMethod
    J!::F
end

"""
    FiniteDiffJacobian(; step=cbrt(eps()))

Central finite differences with relative step `step`. Accurate to `O(step²)`
but requires `2·length(x)` forward-model evaluations per Jacobian.
"""
Base.@kwdef struct FiniteDiffJacobian{T<:Real} <: AbstractJacobianMethod
    step::T = cbrt(eps(Float64))
end

"""
    ForwardDiffJacobian()

Forward-mode automatic differentiation via `ForwardDiff.jl`. Requires
`using ForwardDiff` to activate the package extension.

Falls back at construction time to a `MethodError` if the extension is not loaded.
"""
struct ForwardDiffJacobian <: AbstractJacobianMethod end
