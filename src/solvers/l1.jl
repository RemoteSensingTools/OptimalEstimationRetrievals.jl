# ---------------------------------------------------------------------------
# L1-regularized least squares via FISTA (Beck & Teboulle 2009).
# Solves   min  ½‖y − Kx‖² + α‖x‖₁
# in-place after a one-time Lipschitz-constant estimate (top singular value).
# ---------------------------------------------------------------------------

function solve(prob::LinearProblem, alg::L1Regularized)
    K, y, Sₑ = prob.K, prob.y, prob.Sₑ
    n, m = size(K)
    Kw, yw = _l1_whiten(K, y, Sₑ)

    # Lipschitz constant L = σ_max(Kw)² — one SVD up front.
    L = let s = svdvals(Kw); s[1] * s[1]; end
    α = alg.α

    x      = zeros(eltype(yw), m)
    x_prev = zeros(eltype(yw), m)
    z      = zeros(eltype(yw), m)
    grad   = similar(z)
    Kz     = similar(yw)
    t_k    = 1.0

    sol = InverseSolution(prob)
    converged = false
    iters_used = alg.max_iter
    for k in 1:alg.max_iter
        mul!(Kz, Kw, z)
        @. Kz -= yw
        mul!(grad, transpose(Kw), Kz)
        @. x = z - grad / L
        _soft_threshold!(x, α / L)

        t_next = (1 + sqrt(1 + 4 * t_k * t_k)) / 2
        @. z = x + ((t_k - 1) / t_next) * (x - x_prev)
        if norm(x .- x_prev) ≤ alg.tol * max(1, norm(x))
            converged = true
            iters_used = k
            break
        end
        copyto!(x_prev, x)
        t_k = t_next
    end

    copyto!(sol.x̂, x)
    r = K * x - y
    copyto!(sol.r, r)
    sol.χ² = Sₑ === nothing ? dot(r, r) / max(n - m, 1) :
                              _reduced_chi2(r, Sₑ, n, m)
    sol.iterations = iters_used
    sol.converged = converged
    return sol
end

# Elementwise soft-threshold:  x[i] ← sign(x[i]) · max(|x[i]| − τ, 0).
function _soft_threshold!(x::AbstractVector, τ::Real)
    @inbounds @simd for i in eachindex(x)
        xi = x[i]
        x[i] = xi > τ ? xi - τ : (xi < -τ ? xi + τ : zero(xi))
    end
    return x
end

_l1_whiten(K, y, ::Nothing) = (Matrix(K), Vector(y))
function _l1_whiten(K, y, Sₑ::Diagonal)
    s = inv.(sqrt.(Sₑ.diag))
    return Diagonal(s) * K, s .* y
end
function _l1_whiten(K, y, Sₑ::AbstractMatrix)
    C = cholesky(Symmetric(Matrix(Sₑ)))
    return C.L \ K, C.L \ y
end
