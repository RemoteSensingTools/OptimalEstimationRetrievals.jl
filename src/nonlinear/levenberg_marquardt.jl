# ---------------------------------------------------------------------------
# Levenberg–Marquardt iteration. At each outer iteration we form the
# linearized problem and propose a step with a Marquardt damping λ. The damping
# adds `λ‖x - xᵢ‖²` to the local MAP objective. This is represented by an
# effective covariance and mean, preserving the scientific prior while making
# large λ produce a short step about the current iterate.
# ---------------------------------------------------------------------------

function solve!(sol::InverseSolution{T}, prob::NonlinearProblem,
                 strat::LevenbergMarquardt, ws::NonlinearWorkspace) where {T}
    xₐ, y, Sₐ, Sₑ = prob.xₐ, prob.y, prob.Sₐ, prob.Sₑ
    m = length(xₐ)
    copyto!(ws.x_iter, prob.x₀)
    empty!(sol.convergence_history)
    converged = false
    iters_used = strat.max_iter
    λ = strat.λ_init
    prob.F(ws.Fx, ws.x_iter)
    @. ws.Fx_pert = ws.Fx - y
    @. ws.state_step = ws.x_iter - xₐ
    previous_cost = _quadratic_cost(ws.Fx_pert, Sₑ) +
        _quadratic_cost(ws.state_step, Sₐ)

    for it in 1:strat.max_iter
        prob.F(ws.Fx, ws.x_iter)
        jacobian!(ws.J, prob.jacobian, prob.F, ws.x_iter, ws)

        @. ws.δy = y - ws.Fx
        mul!(ws.δy, ws.J, ws.x_iter, one(T), one(T))

        # Combine the scientific prior with a local LM pseudo-prior centered
        # on xᵢ: S_eff⁻¹ = Sₐ⁻¹ + λI.
        Sₐ_eff = _damp_prior(Sₐ, λ, m)
        _damped_prior_mean!(
            ws.state_metric_scratch,
            ws.jac_scratch,
            Sₐ_eff,
            Sₐ,
            xₐ,
            ws.x_iter,
            λ,
        )
        sub = BayesianLinearProblem(
            ws.J,
            ws.δy,
            ws.state_metric_scratch,
            Sₐ_eff,
            Sₑ,
        )
        _update_whitening!(ws.inner.fa, Sₐ_eff)
        solve!(sol, sub, RodgersQR(), ws.inner)

        # Trial step
        copyto!(ws.x_prev, ws.x_iter)
        copyto!(ws.x_iter, sol.x̂)
        @. ws.x_iter = clamp(ws.x_iter, prob.lower, prob.upper)
        prob.F(ws.Fx, ws.x_iter)
        @. ws.Fx_pert = ws.Fx - y
        @. ws.state_step = ws.x_iter - xₐ
        trial_cost = _quadratic_cost(ws.Fx_pert, Sₑ) +
            _quadratic_cost(ws.state_step, Sₐ)

        if trial_cost ≤ previous_cost + 1.0e-12 * abs(previous_cost)
            λ *= strat.λ_down
            previous_cost = trial_cost
            @. ws.state_step = ws.x_iter - ws.x_prev
            d2 = rodgers_d2!(
                ws.state_metric_scratch,
                ws.state_step,
                sol.Ŝ,
            )
            push!(sol.convergence_history, d2)
            if d2 < strat.tol * m
                converged = true
                iters_used = it
                break
            end
        else
            # Reject step; restore previous iterate and increase damping.
            copyto!(ws.x_iter, ws.x_prev)
            λ *= strat.λ_up
            if λ > 1.0e12
                break    # damping blew up
            end
        end
    end

    _update_whitening!(ws.inner.fa, Sₐ)
    return _finalize_nonlinear!(sol, prob, ws, converged, iters_used)
end

function _update_whitening!(factor::WhiteningFactor{T,Vector{T}}, S::Diagonal) where {T}
    @. factor.rep = inv(sqrt(S.diag))
    return factor
end

function _update_whitening!(
    factor::WhiteningFactor{T,<:LowerTriangular},
    S::AbstractMatrix,
) where {T}
    factor.rep .= cholesky(Symmetric(Matrix(S))).L
    return factor
end

function _update_whitening!(factor::WhiteningFactor, S::UniformScaling)
    fill!(factor.rep, inv(sqrt(S.λ)))
    return factor
end

# ---------- prior damping helpers ----------
# Build Sₐ_eff with Sₐ_eff⁻¹ = Sₐ⁻¹ + λI.

function _damp_prior(Sₐ::Diagonal{T}, λ::Real, m) where {T}
    Diagonal(@. T(1) / (T(1) / Sₐ.diag + T(λ)))
end

function _damp_prior(Sₐ::AbstractMatrix{T}, λ::Real, m) where {T}
    Sₐ_inv = inv(Symmetric(Matrix(Sₐ)))
    @inbounds for i in 1:m
        Sₐ_inv[i, i] += T(λ)
    end
    return inv(Symmetric(Sₐ_inv))
end

function _damp_prior(Sₐ::UniformScaling{T}, λ::Real, m) where {T}
    value = one(T) / (one(T) / Sₐ.λ + T(λ))
    return Diagonal(fill(value, m))
end

function _damped_prior_mean!(
    output,
    scratch,
    effective_covariance::Diagonal,
    covariance::Diagonal,
    prior,
    current,
    λ,
)
    @. output = effective_covariance.diag *
        (prior / covariance.diag + λ * current)
    return output
end

function _damped_prior_mean!(
    output,
    scratch,
    effective_covariance::Diagonal,
    covariance::UniformScaling,
    prior,
    current,
    λ,
)
    @. output = effective_covariance.diag *
        (prior / covariance.λ + λ * current)
    return output
end

function _damped_prior_mean!(
    output,
    scratch,
    effective_covariance::AbstractMatrix,
    covariance::AbstractMatrix,
    prior,
    current,
    λ,
)
    copyto!(scratch, prior)
    ldiv!(cholesky(Symmetric(Matrix(covariance))), scratch)
    @. scratch += λ * current
    mul!(output, effective_covariance, scratch)
    return output
end
