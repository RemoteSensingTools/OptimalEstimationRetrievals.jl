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
    n = length(sol.r); m = length(sol.x̂)
    sol.χ² = _reduced_chi2(sol.r, Sₑ, n, m)
    return sol
end

# `_ldiv_Sₑ(S, X)` returns `S⁻¹ X`. Specialized for `Diagonal` to avoid factorization.
_ldiv_Sₑ(S::Diagonal, X::AbstractMatrix) = Diagonal(inv.(S.diag)) * Matrix(X)
_ldiv_Sₑ(S::AbstractMatrix, X::AbstractMatrix) =
    cholesky(Symmetric(Matrix(S))) \ Matrix(X)

_ldiv_Sₑ(S::Diagonal, x::AbstractVector) = x ./ S.diag
_ldiv_Sₑ(S::AbstractMatrix, x::AbstractVector) =
    cholesky(Symmetric(Matrix(S))) \ Vector(x)

# Reduced χ² = rᵀ Sₑ⁻¹ r / (n - m); guard against n == m.
function _reduced_chi2(r::AbstractVector, Sₑ, n::Integer, m::Integer)
    SeInv_r = _ldiv_Sₑ(Sₑ, r)
    denom = max(n - m, 1)
    return dot(r, SeInv_r) / denom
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
