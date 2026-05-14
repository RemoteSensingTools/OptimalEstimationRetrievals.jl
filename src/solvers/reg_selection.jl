# ---------------------------------------------------------------------------
# Regularization-parameter selection for Tikhonov-type solvers.
#
# All three selectors (L-curve, GCV, Discrepancy) operate by sweeping α over
# a log-spaced grid. For TikhonovL2 we use the SVD of the (whitened) K so the
# sweep is O(grid_size · min(n,m)) flops; for TikhonovSmoothness we brute-force
# call the inner solver at each α.
# ---------------------------------------------------------------------------

# ---------- Public entry: TikhonovL2 with a selector ----------

function solve(prob::LinearProblem, alg::TikhonovL2{<:AbstractRegParamSelector})
    α_opt = _select_alpha(prob, alg, alg.α)
    inner = TikhonovL2(α_opt; xₐ=alg.xₐ)
    return solve(prob, inner)
end

function solve(prob::LinearProblem,
                alg::TikhonovSmoothness{<:AbstractRegParamSelector})
    α_opt = _select_alpha(prob, alg, alg.α)
    inner = TikhonovSmoothness(α_opt; order=alg.order)
    return solve(prob, inner)
end

# ---------- SVD-based scan utilities for TikhonovL2 ----------

# Whiten (K, y) if Sₑ is supplied, then return SVD components plus z = Uᵀ y
# and ‖(I - UUᵀ)y‖² — the part of y not in colspan(K), needed for residuals.
function _svd_sweep_data(prob::LinearProblem)
    K, y, Sₑ = prob.K, prob.y, prob.Sₑ
    Kw, yw = _whiten_for_sweep(K, y, Sₑ)
    F = svd(Kw)
    z = F.U' * yw
    # ‖yw‖² = ‖z‖² + ‖(I - UUᵀ)yw‖²
    resid_null = max(dot(yw, yw) - dot(z, z), 0.0)
    return F.S, z, resid_null, F.V, yw
end

_whiten_for_sweep(K, y, ::Nothing) = (Matrix(K), Vector(y))
function _whiten_for_sweep(K, y, Sₑ::Diagonal)
    s = inv.(sqrt.(Sₑ.diag))
    return Diagonal(s) * K, s .* y
end
function _whiten_for_sweep(K, y, Sₑ::AbstractMatrix)
    C = cholesky(Symmetric(Matrix(Sₑ)))
    Kw = C.L \ K
    yw = C.L \ y
    return Kw, yw
end

# Closed-form residual-norm², solution-seminorm², and hat-trace at parameter α.
# σ, z, resid_null come from `_svd_sweep_data`. xₐ_correction shifts the
# solution when a non-zero prior is requested (handled by caller).
function _tikhonov_l2_stats(σ::AbstractVector, z::AbstractVector,
                             resid_null::Real, α::Real)
    α² = α * α
    res² = resid_null
    sol² = zero(eltype(σ))
    tr_h = zero(eltype(σ))
    @inbounds @simd for i in eachindex(σ)
        σ²i = σ[i] * σ[i]
        denom = σ²i + α²
        fi = σ²i / denom
        # residual contribution from i-th SV: (1 - fi) * z_i ∈ orthogonal direction
        gi = α² / denom
        res² += (gi * z[i])^2
        sol² += (fi * z[i] / σ[i])^2
        tr_h += fi
    end
    return res², sol², tr_h
end

# ---------- α selection — TikhonovL2 ----------

function _select_alpha(prob::LinearProblem, ::TikhonovL2{<:LCurve}, sel::LCurve)
    σ, z, resid_null, _, _ = _svd_sweep_data(prob)
    αs = exp.(range(log(sel.range[1]), log(sel.range[2]); length=sel.n))
    logr = similar(αs); logp = similar(αs)
    @inbounds for (i, α) in enumerate(αs)
        r², p², _ = _tikhonov_l2_stats(σ, z, resid_null, α)
        logr[i] = 0.5 * log(max(r², eps()))
        logp[i] = 0.5 * log(max(p², eps()))
    end
    return αs[_lcurve_corner(logr, logp)]
end

function _select_alpha(prob::LinearProblem, ::TikhonovL2{<:GCV}, sel::GCV)
    σ, z, resid_null, _, _ = _svd_sweep_data(prob)
    n = length(prob.y)
    αs = exp.(range(log(sel.range[1]), log(sel.range[2]); length=sel.n))
    scores = similar(αs)
    @inbounds for (i, α) in enumerate(αs)
        r², _, tr_h = _tikhonov_l2_stats(σ, z, resid_null, α)
        denom = (n - tr_h)
        scores[i] = denom > 0 ? r² / (denom * denom) : Inf
    end
    return αs[argmin(scores)]
end

function _select_alpha(prob::LinearProblem, ::TikhonovL2{<:DiscrepancyPrinciple},
                       sel::DiscrepancyPrinciple)
    σ, z, resid_null, _, _ = _svd_sweep_data(prob)
    n = length(prob.y)
    target = sel.σ * sel.σ * n
    # ‖r(α)‖² is monotone increasing in α — bisect.
    α_lo, α_hi = 1.0e-12, 1.0e6
    for _ in 1:60
        α_mid = sqrt(α_lo * α_hi)
        r², _, _ = _tikhonov_l2_stats(σ, z, resid_null, α_mid)
        if r² < target
            α_lo = α_mid
        else
            α_hi = α_mid
        end
    end
    return sqrt(α_lo * α_hi)
end

# ---------- α selection — TikhonovSmoothness (brute-force sweep) ----------

function _select_alpha(prob::LinearProblem,
                       alg::TikhonovSmoothness{<:LCurve}, sel::LCurve)
    αs = exp.(range(log(sel.range[1]), log(sel.range[2]); length=sel.n))
    logr = similar(αs); logp = similar(αs)
    L = diff_operator(eltype(prob.y), size(prob.K, 2), alg.order)
    sol = InverseSolution(prob)
    for (i, α) in enumerate(αs)
        inner = TikhonovSmoothness(α; order=alg.order)
        ws = allocate_workspace(prob, inner)
        solve!(sol, prob, inner, ws)
        logr[i] = 0.5 * log(max(dot(sol.r, sol.r), eps()))
        Lx = L * sol.x̂
        logp[i] = 0.5 * log(max(dot(Lx, Lx), eps()))
    end
    return αs[_lcurve_corner(logr, logp)]
end

function _select_alpha(prob::LinearProblem,
                       alg::TikhonovSmoothness{<:GCV}, sel::GCV)
    αs = exp.(range(log(sel.range[1]), log(sel.range[2]); length=sel.n))
    n = length(prob.y)
    scores = similar(αs)
    sol = InverseSolution(prob)
    for (i, α) in enumerate(αs)
        inner = TikhonovSmoothness(α; order=alg.order)
        ws = allocate_workspace(prob, inner)
        solve!(sol, prob, inner, ws)
        # Approximate hat-trace via influence matrix — for moderate m
        # solve the small auxiliary system. This is O(n·m²) per α.
        tr_h = _influence_trace(prob, inner)
        denom = n - tr_h
        scores[i] = denom > 0 ? dot(sol.r, sol.r) / (denom * denom) : Inf
    end
    return αs[argmin(scores)]
end

# Influence matrix trace for TikhonovSmoothness: tr(K (KᵀK + α² LᵀL)⁻¹ Kᵀ).
function _influence_trace(prob::LinearProblem, alg::TikhonovSmoothness)
    K = prob.K
    α = alg.α isa FixedAlpha ? alg.α.α : alg.α   # accept scalar or wrapped
    L = diff_operator(eltype(K), size(K, 2), alg.order)
    KtK = K' * K
    LtL = Matrix(L)' * Matrix(L)
    M = KtK + (α * α) * LtL
    return tr(KtK / Symmetric(M))
end

# ---------- L-curve corner via discrete curvature in log-log space ----------

function _lcurve_corner(logr::AbstractVector, logp::AbstractVector)
    n = length(logr); @assert n == length(logp)
    n ≥ 3 || return 1
    best_i = 2; best_κ = -Inf
    @inbounds for i in 2:(n - 1)
        r1 = (logr[i + 1] - logr[i - 1]) / 2
        p1 = (logp[i + 1] - logp[i - 1]) / 2
        r2 = logr[i + 1] - 2 * logr[i] + logr[i - 1]
        p2 = logp[i + 1] - 2 * logp[i] + logp[i - 1]
        κ = 2 * (r1 * p2 - r2 * p1) / (r1 * r1 + p1 * p1)^1.5
        if κ > best_κ
            best_κ = κ; best_i = i
        end
    end
    return best_i
end
