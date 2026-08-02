"""
    averaging_kernel(sol) -> Matrix

Return the averaging-kernel matrix `A = ∂x̂/∂x_true`. Diagonal entries indicate
per-element sensitivity; `tr(A)` is the [`degrees_of_freedom`](@ref) for signal.
"""
averaging_kernel(sol::InverseSolution) = sol.A

"""
    gain_matrix(sol) -> Matrix

Return the gain matrix `G = ∂x̂/∂y = Ŝ Kᵀ Sₑ⁻¹`.
"""
gain_matrix(sol::InverseSolution) = sol.G

"""
    degrees_of_freedom(sol) -> Real

Return the degrees of freedom for signal `dof = tr(A)`. For an unconstrained
retrieval of `m` parameters from `n` measurements, `dof ≤ min(n, m)`.
"""
degrees_of_freedom(sol::InverseSolution) = sol.dof

"""
    measurement_degrees_of_freedom(sol) -> Real

Return the effective measurement-space degrees of freedom
`length(sol.r) - tr(A)`. This is the appropriate residual denominator for a
Bayesian retrieval with partially constrained state-vector elements.
"""
measurement_degrees_of_freedom(sol::InverseSolution) =
    max(length(sol.r) - degrees_of_freedom(sol), one(eltype(sol.r)))

"""
    information_content(sol) -> Real

Return the Shannon information content of the retrieval (in bits):
`H = -½ log₂ det(Iₘ - A)`.
"""
information_content(sol::InverseSolution) = sol.info_content

"""
    posterior_std(sol) -> Vector

Return the marginal posterior standard deviations `sqrt.(diag(Ŝ))`.
"""
posterior_std(sol::InverseSolution) = sqrt.(diag(sol.Ŝ))

# ---------------------------------------------------------------------------
# Internal helpers used by solvers — fill the diagnostic fields of `sol`.
# ---------------------------------------------------------------------------

"""
    fill_diagnostics!(sol, K, Sₑ, Ŝ, A; r=sol.r, dof=tr(A))

Populate `sol.A`, `sol.G`, `sol.Ŝ`, `sol.dof`, `sol.info_content`, and `sol.χ²`
given the already-computed posterior covariance `Ŝ`, averaging kernel `A`,
Jacobian `K`, and measurement covariance `Sₑ`.
"""
function fill_diagnostics!(sol::InverseSolution{T},
                            K::AbstractMatrix, Sₑ,
                            Ŝ::AbstractMatrix, A::AbstractMatrix) where {T}
    copyto!(sol.A, A)
    sol.Ŝ = Symmetric(Matrix(Ŝ))

    # Gain matrix G = Ŝ Kᵀ Sₑ⁻¹  — write into sol.G (m × n)
    KtSeInv = _ldiv_Sₑ(Sₑ, transpose(K))      # m × n
    mul!(sol.G, Ŝ, KtSeInv)

    sol.dof = tr(A)
    sol.info_content = _shannon_info(A)
    n = length(sol.r)
    sol.χ² = _reduced_chi2(sol.r, Sₑ, n, sol.dof)
    return sol
end

# `_ldiv_Sₑ(S, X)` returns `S⁻¹ X`. Specialized for `Diagonal` to avoid factorization.
_ldiv_Sₑ(S::Diagonal, X::AbstractMatrix) = Diagonal(inv.(S.diag)) * Matrix(X)
_ldiv_Sₑ(S::UniformScaling, X::AbstractMatrix) = Matrix(X) ./ S.λ
_ldiv_Sₑ(S::AbstractMatrix, X::AbstractMatrix) =
    cholesky(Symmetric(Matrix(S))) \ Matrix(X)

_ldiv_Sₑ(S::Diagonal, x::AbstractVector) = x ./ S.diag
_ldiv_Sₑ(S::UniformScaling, x::AbstractVector) = x ./ S.λ
_ldiv_Sₑ(S::AbstractMatrix, x::AbstractVector) =
    cholesky(Symmetric(Matrix(S))) \ Vector(x)

# Reduced χ² = rᵀ Sₑ⁻¹ r / (n - m_eff), where m_eff = tr(A) for
# Bayesian problems and the state dimension for unconstrained least squares.
function _reduced_chi2(
    r::AbstractVector,
    Sₑ,
    n::Integer,
    effective_parameters::Real,
)
    SeInv_r = _ldiv_Sₑ(Sₑ, r)
    denom = max(n - effective_parameters, one(effective_parameters))
    return dot(r, SeInv_r) / denom
end

function _quadratic_cost(delta::AbstractVector, covariance::Diagonal)
    cost = zero(eltype(delta))
    @inbounds @simd for index in eachindex(delta)
        cost += abs2(delta[index]) / covariance.diag[index]
    end
    return cost
end

function _quadratic_cost(delta::AbstractVector, covariance::UniformScaling)
    return sum(abs2, delta) / covariance.λ
end

function _quadratic_cost(delta::AbstractVector, covariance::AbstractMatrix)
    return dot(delta, Symmetric(covariance) \ delta)
end

# Shannon information content in bits: -0.5 log2(det(I - A)).
# Use the eigvals to guard against negative determinant due to rounding.
function _shannon_info(A::AbstractMatrix)
    m = size(A, 1)
    M = I(m) - A
    λs = eigvals(Symmetric((M + M') / 2))
    s = zero(eltype(A))
    @inbounds for λ in λs
        # Clamp away from zero/negatives produced by rounding on nearly-singular M.
        s += log2(max(λ, eps(eltype(A))))
    end
    return -s / 2
end
