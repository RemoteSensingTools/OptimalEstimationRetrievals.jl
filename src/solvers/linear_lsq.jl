# ---------------------------------------------------------------------------
# Unweighted linear least squares: solve K x ≈ y
# ---------------------------------------------------------------------------

"""
    solve(prob::LinearProblem) -> InverseSolution

Solve the linear least-squares problem `min ‖y − K x‖²`. When `prob.Sₑ` is
non-`nothing`, the residual is whitened first.

The returned [`InverseSolution`](@ref) populates `x̂`, `r`, and `χ²`. Posterior
covariance and averaging-kernel diagnostics are **not** computed — see
[`BayesianLinearProblem`](@ref) for the Bayesian variant that includes them.
"""
function solve(prob::LinearProblem)
    ws = allocate_workspace(prob, nothing)
    sol = InverseSolution(prob)
    solve!(sol, prob, nothing, ws)
end

"""
    solve!(sol, prob::LinearProblem, ::Any, ws::LinearLSQWorkspace) -> sol

In-place linear least squares with preallocated workspace. The `alg` slot is
ignored (any value); a single algorithm exists for [`LinearProblem`](@ref).
"""
function solve!(sol::InverseSolution, prob::LinearProblem,
                 _alg, ws::LinearLSQWorkspace)
    K, y, Sₑ = prob.K, prob.y, prob.Sₑ
    _whiten!(ws.Kw, ws.yw, K, y, Sₑ)
    # Direct QR-based backslash on whitened system.
    F = qr(ws.Kw)
    ldiv!(ws.Δx̂, F, ws.yw)
    copyto!(sol.x̂, ws.Δx̂)
    # Residual in original (un-whitened) space:
    mul!(ws.r, K, sol.x̂)
    @. ws.r -= y
    copyto!(sol.r, ws.r)
    n, m = size(K)
    sol.χ² = Sₑ === nothing ? dot(sol.r, sol.r) / max(n - m, 1) :
                              _reduced_chi2(sol.r, Sₑ, n, m)
    sol.iterations = 1
    sol.converged = true
    return sol
end

# Whiten the linear system. When `Sₑ === nothing`, the views just alias.
function _whiten!(Kw, yw, K, y, ::Nothing)
    Kw === K || copyto!(Kw, K)
    copyto!(yw, y)
    return Kw, yw
end

function _whiten!(Kw, yw, K, y, Sₑ::Diagonal)
    @inbounds for i in eachindex(y)
        s = inv(sqrt(Sₑ.diag[i]))
        yw[i] = s * y[i]
        @simd for j in axes(K, 2)
            Kw[i, j] = s * K[i, j]
        end
    end
    return Kw, yw
end

function _whiten!(Kw, yw, K, y, Sₑ::AbstractMatrix)
    # General symmetric Sₑ — Cholesky factor L, then Kw = L⁻¹ K, yw = L⁻¹ y.
    C = cholesky(Symmetric(Matrix(Sₑ)))
    copyto!(Kw, K); ldiv!(C.L, Kw)
    copyto!(yw, y); ldiv!(C.L, yw)
    return Kw, yw
end
