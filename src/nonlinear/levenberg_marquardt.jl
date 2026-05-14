# ---------------------------------------------------------------------------
# Levenberg–Marquardt iteration. At each outer iteration we form the
# linearized problem and propose a step with a Marquardt damping λ. The damping
# is applied as `Sₐ_eff⁻¹ = Sₐ⁻¹ + λI`, i.e. the prior is *tightened* when λ
# is large (short, conservative step) and relaxed when λ is small (close to GN).
# ---------------------------------------------------------------------------

function solve!(sol::InverseSolution{T}, prob::NonlinearProblem,
                 strat::LevenbergMarquardt, ws::NonlinearWorkspace) where {T}
    xₐ, y, Sₐ, Sₑ = prob.xₐ, prob.y, prob.Sₐ, prob.Sₑ
    n = length(y); m = length(xₐ)
    copyto!(ws.x_iter, xₐ)
    empty!(sol.convergence_history)
    converged = false
    iters_used = strat.max_iter
    λ = strat.λ_init
    prev_χ² = Inf

    for it in 1:strat.max_iter
        prob.F(ws.Fx, ws.x_iter)
        jacobian!(ws.J, prob.jacobian, prob.F, ws.x_iter, ws)

        @. ws.δy = y - ws.Fx
        mul!(ws.δy, ws.J, ws.x_iter, one(T), one(T))

        # Damp Sₐ → Sₐ_eff such that Sₐ_eff⁻¹ = Sₐ⁻¹ + λ I.
        Sₐ_eff = _damp_prior(Sₐ, λ, m)
        # New inner workspace because Sₐ_eff changes shape/values across iters
        sub = BayesianLinearProblem(ws.J, ws.δy, xₐ, Sₐ_eff, Sₑ)
        inner = allocate_workspace(sub, RodgersQR())
        solve!(sol, sub, RodgersQR(), inner)

        # Trial step
        copyto!(ws.x_prev, ws.x_iter)
        copyto!(ws.x_iter, sol.x̂)
        prob.F(ws.Fx, ws.x_iter)
        χ²_new = _reduced_chi2(ws.Fx .- y, Sₑ, n, m)

        if χ²_new ≤ prev_χ² + 1.0e-12 * abs(prev_χ²)
            λ *= strat.λ_down
            prev_χ² = χ²_new
            δx = ws.x_iter .- ws.x_prev
            d2 = rodgers_d2(δx, sol.Ŝ)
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

    prob.F(ws.Fx, ws.x_iter)
    @. sol.r = ws.Fx - y
    sol.χ² = _reduced_chi2(sol.r, Sₑ, n, m)
    sol.converged = converged
    sol.iterations = iters_used
    return sol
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

function _damp_prior(Sₐ::UniformScaling, λ::Real, m)
    Diagonal(fill(1.0 / (1.0 / Sₐ.λ + λ), m))
end
