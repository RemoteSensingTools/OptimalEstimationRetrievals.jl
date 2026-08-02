"""
    InverseSolution{T}

Container for the output of [`solve`](@ref). All fields are populated by
solvers via `solve!`. Diagnostic fields (`A`, `G`, `dof`, `info_content`) may
be left as the zero-array if a solver was called with `errorAnalysis=false`.

Fields:
- `x̂`             : retrieved state vector
- `Ŝ`             : posterior covariance (symmetric)
- `A`             : averaging-kernel matrix `∂x̂/∂x_true`
- `G`             : gain matrix `∂x̂/∂y`
- `r`             : measurement residual `K x̂ - y` (linear) or `F(x̂) - y` (nonlinear)
- `χ²`            : reduced chi-square `rᵀ Sₑ⁻¹ r / (n - tr(A))`
- `dof`           : degrees of freedom for signal, `tr(A)`
- `info_content`  : Shannon information content `-½ log₂ det(I - A)`
- `iterations`    : iterations consumed (1 for linear)
- `converged`     : whether convergence criteria were met
- `convergence_history` : χ² (or cost) at each iteration; empty for direct linear
"""
mutable struct InverseSolution{T<:Real}
    x̂::Vector{T}
    Ŝ::Symmetric{T,Matrix{T}}
    A::Matrix{T}
    G::Matrix{T}
    r::Vector{T}
    χ²::T
    dof::T
    info_content::T
    iterations::Int
    converged::Bool
    convergence_history::Vector{T}
end

"""
    InverseSolution{T}(n, m) where {T}

Construct an `InverseSolution` with zero-initialized buffers for an
`n`-measurement, `m`-state problem.
"""
function InverseSolution{T}(n::Integer, m::Integer) where {T<:Real}
    InverseSolution{T}(
        zeros(T, m),
        Symmetric(zeros(T, m, m)),
        zeros(T, m, m),
        zeros(T, m, n),
        zeros(T, n),
        zero(T), zero(T), zero(T),
        0, false, T[],
    )
end

InverseSolution(prob::AbstractInverseProblem) =
    InverseSolution{eltype(prob.y)}(measurement_length(prob), state_length(prob))

function Base.show(io::IO, ::MIME"text/plain", sol::InverseSolution)
    n = length(sol.r); m = length(sol.x̂)
    println(io, "InverseSolution{", eltype(sol.x̂), "} (n=", n, ", m=", m, ")")
    println(io, "  converged          : ", sol.converged,
                " in ", sol.iterations, " iteration(s)")
    println(io, "  χ²_reduced         : ", sol.χ²)
    println(io, "  degrees of freedom : ", sol.dof)
    println(io, "  Shannon info (bits): ", sol.info_content)
    print(io,   "  ‖x̂‖₂              : ", sqrt(sum(abs2, sol.x̂)))
end
