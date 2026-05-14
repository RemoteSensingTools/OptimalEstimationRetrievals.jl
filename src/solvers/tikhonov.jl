# ---------------------------------------------------------------------------
# Tikhonov-regularized least squares.
#
# Both variants build an augmented (n + p) × m linear system and solve via QR.
# When `prob.Sₑ` is supplied, the measurement block is whitened by Sₑ^{-1/2}.
#
#   TikhonovL2         : penalty  α ‖x − xₐ‖²,  p = m
#   TikhonovSmoothness : penalty  α ‖L_k x‖²,    p = m − k
# ---------------------------------------------------------------------------

# ---------- allocate_workspace ----------

function allocate_workspace(prob::LinearProblem{T},
                             ::TikhonovL2{<:FixedAlpha}) where {T}
    n, m = size(prob.K)
    TikhonovL2Workspace{T}(
        Matrix{T}(undef, n + m, m), Vector{T}(undef, n + m),
        Vector{T}(undef, m), Vector{T}(undef, n),
    )
end

function allocate_workspace(prob::LinearProblem{T},
                             alg::TikhonovSmoothness{<:FixedAlpha}) where {T}
    n, m = size(prob.K)
    L = diff_operator(T, m, alg.order)
    p = size(L, 1)
    TikhonovSmoothnessWorkspace{T,typeof(L)}(
        Matrix{T}(undef, n + p, m), Vector{T}(undef, n + p),
        L, Vector{T}(undef, m), Vector{T}(undef, n),
    )
end

# ---------- TikhonovL2 ----------

"""
    solve(prob::LinearProblem, alg::TikhonovL2)

Solve `min ‖y − Kx‖² + α² ‖x − xₐ‖²` (optionally with measurement-covariance
whitening via `prob.Sₑ`). The minimum-norm solution is obtained by QR of the
augmented system.
"""
function solve(prob::LinearProblem, alg::TikhonovL2{<:FixedAlpha})
    ws = allocate_workspace(prob, alg)
    sol = InverseSolution(prob)
    solve!(sol, prob, alg, ws)
end

function solve!(sol::InverseSolution{T}, prob::LinearProblem,
                 alg::TikhonovL2{<:FixedAlpha}, ws::TikhonovL2Workspace) where {T}
    α = alg.α.α
    K, y, Sₑ = prob.K, prob.y, prob.Sₑ
    xₐ = alg.xₐ === nothing ? nothing : alg.xₐ
    n, m = size(K)

    # Top block: whiten K, y into lhs[1:n, :], rhs[1:n].
    @views _tikh_whiten!(ws.lhs[1:n, :], ws.rhs[1:n], K, y, Sₑ)
    # Bottom block: α I_m   and  α xₐ   (or 0 if xₐ === nothing).
    @views fill!(ws.lhs[n+1:n+m, :], zero(T))
    @inbounds for i in 1:m
        ws.lhs[n + i, i] = α
        ws.rhs[n + i] = xₐ === nothing ? zero(T) : α * xₐ[i]
    end

    F = qr!(ws.lhs)
    ldiv!(ws.Δx̂, F, ws.rhs)
    copyto!(sol.x̂, ws.Δx̂)

    # Residual in original (un-whitened) space
    mul!(ws.r, K, sol.x̂)
    @. sol.r = ws.r - y
    sol.χ² = Sₑ === nothing ? dot(sol.r, sol.r) / max(n - m, 1) :
                              _reduced_chi2(sol.r, Sₑ, n, m)
    sol.iterations = 1
    sol.converged = true
    return sol
end

# ---------- TikhonovSmoothness ----------

function solve(prob::LinearProblem, alg::TikhonovSmoothness{<:FixedAlpha})
    ws = allocate_workspace(prob, alg)
    sol = InverseSolution(prob)
    solve!(sol, prob, alg, ws)
end

function solve!(sol::InverseSolution{T}, prob::LinearProblem,
                 alg::TikhonovSmoothness{<:FixedAlpha},
                 ws::TikhonovSmoothnessWorkspace) where {T}
    α = alg.α.α
    K, y, Sₑ = prob.K, prob.y, prob.Sₑ
    n, m = size(K)
    p = size(ws.L, 1)

    @views _tikh_whiten!(ws.lhs[1:n, :], ws.rhs[1:n], K, y, Sₑ)
    # Bottom block: α L (sparse → write dense rows once).
    @inbounds for i in 1:p
        for j in 1:m
            ws.lhs[n + i, j] = α * ws.L[i, j]
        end
        ws.rhs[n + i] = zero(T)
    end

    F = qr!(ws.lhs)
    ldiv!(ws.Δx̂, F, ws.rhs)
    copyto!(sol.x̂, ws.Δx̂)

    mul!(ws.r, K, sol.x̂)
    @. sol.r = ws.r - y
    sol.χ² = Sₑ === nothing ? dot(sol.r, sol.r) / max(n - m, 1) :
                              _reduced_chi2(sol.r, Sₑ, n, m)
    sol.iterations = 1
    sol.converged = true
    return sol
end

# ---------- Whitening helper for the measurement block ----------

function _tikh_whiten!(Kw, yw, K, y, ::Nothing)
    copyto!(Kw, K)
    copyto!(yw, y)
end

function _tikh_whiten!(Kw, yw, K, y, Sₑ::Diagonal)
    @inbounds for i in eachindex(y)
        s = inv(sqrt(Sₑ.diag[i]))
        yw[i] = s * y[i]
        @simd for j in axes(K, 2)
            Kw[i, j] = s * K[i, j]
        end
    end
end

function _tikh_whiten!(Kw, yw, K, y, Sₑ::AbstractMatrix)
    C = cholesky(Symmetric(Matrix(Sₑ)))
    copyto!(Kw, K); ldiv!(C.L, Kw)
    copyto!(yw, y); ldiv!(C.L, yw)
end
