# ---------------------------------------------------------------------------
# Rodgers-style linear Bayesian inverse problem.
# Two algorithms with identical semantics, different numerical paths:
#   * RodgersQR     — augmented-system QR (eq. 5.43), stable for ill-conditioned K
#   * RodgersNormal — normal-equation form (eq. 4.5), faster for small/well-conditioned K
# ---------------------------------------------------------------------------

"""
    solve(prob::BayesianLinearProblem, alg=RodgersQR()) -> InverseSolution

Solve the linear Bayesian inverse problem `prob` with algorithm `alg`. Allocates
a workspace internally — for repeated solves with the same problem shape, prefer
[`solve!`](@ref) with a workspace from [`allocate_workspace`](@ref).
"""
function solve(prob::BayesianLinearProblem, alg::RodgersQR=RodgersQR())
    ws = allocate_workspace(prob, alg)
    sol = InverseSolution(prob)
    solve!(sol, prob, alg, ws)
end

function solve(prob::BayesianLinearProblem, alg::RodgersNormal)
    ws = allocate_workspace(prob, alg)
    sol = InverseSolution(prob)
    solve!(sol, prob, alg, ws)
end

# ---------------------------------------------------------------------------
# RodgersQR
# ---------------------------------------------------------------------------

function solve!(sol::InverseSolution, prob::BayesianLinearProblem,
                 ::RodgersQR, ws::RodgersQRWorkspace)
    K, y, xₐ, Sₑ = prob.K, prob.y, prob.xₐ, prob.Sₑ
    n, m = size(K)

    # ----- Build augmented LHS and RHS -----
    # δy = y - K xₐ
    mul!(ws.δy, K, xₐ)
    @. ws.δy = y - ws.δy

    # Top block: lhs[1:n, :] = Sₑ^{-1/2} K  (whitened K)
    @views _whiten_matrix!(ws.lhs[1:n, :], ws.fe, K)
    # Top RHS: rhs[1:n] = Sₑ^{-1/2} δy
    @views _whiten_vector!(ws.rhs[1:n], ws.fe, ws.δy)

    # Bottom block: lhs[n+1:n+m, :] = Sₐ^{-1/2}, rhs[n+1:n+m] = 0
    @views _fill_sqrt_inv!(ws.lhs[n+1:n+m, :], ws.fa)
    @views fill!(ws.rhs[n+1:n+m], 0)

    # ----- QR factor and solve -----
    F = qr!(ws.lhs)
    ldiv!(ws.Δx̂, F, ws.rhs)
    @. sol.x̂ = xₐ + ws.Δx̂

    # ----- Posterior covariance Ŝ = R⁻¹ R⁻ᵀ -----
    copyto!(ws.R_inv, F.R)
    LinearAlgebra.inv!(UpperTriangular(ws.R_inv))
    mul!(ws.Ŝ, ws.R_inv, transpose(ws.R_inv))

    # ----- Averaging kernel A = Ŝ Kᵀ Sₑ⁻¹ K, gain G = Ŝ Kᵀ Sₑ⁻¹ -----
    _apply_Se_inv!(ws.SeInvK, ws.fe, K)             # SeInvK = Sₑ⁻¹ K
    mul!(ws.KtSeInvK, transpose(K), ws.SeInvK)
    mul!(ws.A, ws.Ŝ, ws.KtSeInvK)
    mul!(ws.G, ws.Ŝ, transpose(ws.SeInvK))

    # ----- residual and copy into solution -----
    mul!(ws.Kx, K, sol.x̂)
    @. sol.r = ws.Kx - y

    _commit!(sol, ws.Ŝ, ws.A, ws.G, K, ws.fe, n, m)
    return sol
end

# ---------------------------------------------------------------------------
# RodgersNormal
# ---------------------------------------------------------------------------

function solve!(sol::InverseSolution{T}, prob::BayesianLinearProblem,
                 ::RodgersNormal, ws::RodgersNormalWorkspace) where {T}
    K, y, xₐ, Sₐ, Sₑ = prob.K, prob.y, prob.xₐ, prob.Sₐ, prob.Sₑ
    n, m = size(K)

    # ----- δy = y - K xₐ -----
    mul!(ws.δy, K, xₐ)
    @. ws.δy = y - ws.δy

    # ----- Sₑ⁻¹ K and Kᵀ Sₑ⁻¹ -----
    _apply_Se_inv!(ws.SeInvK, _whitening_for(Sₑ, n, T), K)
    transpose!(ws.KtSeInv, ws.SeInvK)

    # ----- KᵀSₑ⁻¹K and (KᵀSₑ⁻¹K + Sₐ⁻¹) -----
    mul!(ws.KtSeInvK, ws.KtSeInv, K)
    @. ws.M = ws.KtSeInvK + ws.Sₐ_inv

    # ----- Solve M Δx̂ = KᵀSₑ⁻¹ δy via Cholesky -----
    mul!(ws.rhs, ws.KtSeInv, ws.δy)
    Mchol = cholesky!(Symmetric(ws.M))
    copyto!(ws.Δx̂, ws.rhs)
    ldiv!(Mchol, ws.Δx̂)
    @. sol.x̂ = xₐ + ws.Δx̂

    # ----- Ŝ = M⁻¹ in place: factor lower-triangular and invert -----
    copyto!(ws.Ŝ, Mchol.L)
    LinearAlgebra.inv!(LowerTriangular(ws.Ŝ))
    # Ŝ = L⁻ᵀ L⁻¹: form by mul of inverse triangular with its transpose.
    mul!(ws.A, transpose(ws.Ŝ), ws.Ŝ)   # reuse ws.A as a scratch first
    copyto!(ws.Ŝ, ws.A)

    # ----- A and G -----
    mul!(ws.A, ws.Ŝ, ws.KtSeInvK)
    mul!(ws.G, ws.Ŝ, ws.KtSeInv)

    # ----- residual -----
    mul!(ws.Kx, K, sol.x̂)
    @. sol.r = ws.Kx - y

    _commit!(sol, ws.Ŝ, ws.A, ws.G, K, _whitening_for(Sₑ, n, T), n, m)
    return sol
end

# ---------------------------------------------------------------------------
# Shared post-processing
# ---------------------------------------------------------------------------

function _commit!(sol::InverseSolution{T}, Ŝ_buf, A_buf, G_buf, K, fe, n, m) where {T}
    sol.Ŝ = Symmetric(copy(Ŝ_buf))
    copyto!(sol.A, A_buf)
    copyto!(sol.G, G_buf)
    sol.dof = tr(A_buf)
    sol.info_content = _shannon_info(A_buf)
    sol.χ² = _reduced_chi2_white(sol.r, fe, n, sol.dof)
    sol.iterations = 1
    sol.converged = true
    return sol
end

# Compute (n - tr(A))⁻¹ rᵀ Sₑ⁻¹ r using cached whitening — no factorization.
function _reduced_chi2_white(
    r::AbstractVector{T},
    fe::WhiteningFactor,
    n,
    effective_parameters,
) where {T}
    s = zero(T)
    if fe.rep isa AbstractVector            # Diagonal Sₑ
        @inbounds @simd for i in eachindex(r)
            ri = fe.rep[i] * r[i]
            s += ri * ri
        end
    else                                    # General Sₑ — LowerTriangular L of Sₑ
        tmp = similar(r)
        copyto!(tmp, r)
        ldiv!(fe.rep, tmp)
        s = dot(tmp, tmp)
    end
    return s / max(n - effective_parameters, one(T))
end

# ---------------------------------------------------------------------------
# Whitening primitives — dispatch on `WhiteningFactor` representation
# ---------------------------------------------------------------------------

# Sₑ⁻¹ K — out_n×m ← Sₑ⁻¹ K, with `fe = WhiteningFactor(Sₑ)`.
function _apply_Se_inv!(out::AbstractMatrix, fe::WhiteningFactor{T,Vector{T}},
                         K::AbstractMatrix) where {T}
    d = fe.rep
    @inbounds for j in axes(K, 2)
        @simd for i in axes(K, 1)
            out[i, j] = (d[i] * d[i]) * K[i, j]      # d[i] = 1/√Sₑᵢᵢ → d² = 1/Sₑᵢᵢ
        end
    end
    return out
end

function _apply_Se_inv!(out::AbstractMatrix,
                         fe::WhiteningFactor{T,LowerTriangular{T,Matrix{T}}},
                         K::AbstractMatrix) where {T}
    # Sₑ⁻¹ = L⁻ᵀ L⁻¹; out = L⁻ᵀ (L⁻¹ K).
    copyto!(out, K)
    ldiv!(fe.rep, out)
    ldiv!(transpose(fe.rep), out)
    return out
end

# Sₑ^{-1/2} K — top block of Rodgers QR augmented matrix.
function _whiten_matrix!(out::AbstractMatrix, fe::WhiteningFactor{T,Vector{T}},
                         K::AbstractMatrix) where {T}
    d = fe.rep
    @inbounds for j in axes(K, 2)
        @simd for i in axes(K, 1)
            out[i, j] = d[i] * K[i, j]
        end
    end
    return out
end

function _whiten_matrix!(out::AbstractMatrix,
                         fe::WhiteningFactor{T,LowerTriangular{T,Matrix{T}}},
                         K::AbstractMatrix) where {T}
    copyto!(out, K)
    ldiv!(fe.rep, out)
    return out
end

function _whiten_vector!(out::AbstractVector, fe::WhiteningFactor{T,Vector{T}},
                         y::AbstractVector) where {T}
    d = fe.rep
    @inbounds @simd for i in eachindex(y)
        out[i] = d[i] * y[i]
    end
    return out
end

function _whiten_vector!(out::AbstractVector,
                         fe::WhiteningFactor{T,LowerTriangular{T,Matrix{T}}},
                         y::AbstractVector) where {T}
    copyto!(out, y)
    ldiv!(fe.rep, out)
    return out
end

# Bottom block: write Sₐ^{-1/2} into an m×m target matrix.
function _fill_sqrt_inv!(out::AbstractMatrix, fa::WhiteningFactor{T,Vector{T}}) where {T}
    fill!(out, zero(T))
    d = fa.rep
    @inbounds for i in eachindex(d)
        out[i, i] = d[i]
    end
    return out
end

function _fill_sqrt_inv!(out::AbstractMatrix,
                         fa::WhiteningFactor{T,LowerTriangular{T,Matrix{T}}}) where {T}
    # out = L⁻¹ (i.e. Sₐ^{-1/2} for Sₐ = L Lᵀ).
    L = fa.rep
    copyto!(out, Matrix(I, size(out)...))
    ldiv!(L, out)
    return out
end
