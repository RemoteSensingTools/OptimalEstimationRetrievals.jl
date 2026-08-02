# ---------------------------------------------------------------------------
# Gauss–Newton iteration for NonlinearProblem.
# Each step linearizes F around the current iterate and solves the linear
# Bayesian sub-problem with `RodgersQR`, reusing the nonlinear workspace.
# ---------------------------------------------------------------------------

function allocate_workspace(prob::NonlinearProblem{T},
                             _strat::AbstractNonlinearStrategy=GaussNewton()) where {T}
    n = length(prob.y); m = length(prob.xₐ)
    Jbuf = Matrix{T}(undef, n, m)
    ybuf = Vector{T}(undef, n)
    sub = BayesianLinearProblem(Jbuf, ybuf, prob.xₐ, prob.Sₐ, prob.Sₑ)
    inner = allocate_workspace(sub, RodgersQR())
    NonlinearWorkspace{T,typeof(inner)}(
        inner, Jbuf, similar(prob.y),
        Vector{T}(undef, n),                 # δy
        similar(prob.xₐ), similar(prob.xₐ),  # x_iter, x_prev
        Vector{T}(undef, m),                 # state_step
        Vector{T}(undef, m),                 # state_metric_scratch
        Vector{T}(undef, m),                 # jac_scratch
        Vector{T}(undef, n),                 # Fx_pert
    )
end

"""
    solve(prob::NonlinearProblem, strat::AbstractNonlinearStrategy=GaussNewton())

Solve a nonlinear Bayesian inverse problem by iterative linearization. The
inner linear solve uses `RodgersQR` for numerical stability.
"""
function solve(prob::NonlinearProblem,
                strat::AbstractNonlinearStrategy=GaussNewton())
    ws = allocate_workspace(prob, strat)
    sol = InverseSolution(prob)
    solve!(sol, prob, strat, ws)
end

function solve!(sol::InverseSolution{T}, prob::NonlinearProblem,
                 strat::GaussNewton, ws::NonlinearWorkspace) where {T}
    xₐ, y, Sₐ, Sₑ = prob.xₐ, prob.y, prob.Sₐ, prob.Sₑ
    n = length(y); m = length(xₐ)
    copyto!(ws.x_iter, prob.x₀)
    empty!(sol.convergence_history)
    converged = false
    iters_used = strat.max_iter

    for it in 1:strat.max_iter
        # Forward model and Jacobian at current iterate
        prob.F(ws.Fx, ws.x_iter)
        jacobian!(ws.J, prob.jacobian, prob.F, ws.x_iter, ws)

        # Effective measurement y_eff = y − F(xᵢ) + J·xᵢ. The Rodgers sub-solve
        # internally subtracts J·xₐ to form its own δy, so we pre-cancel by
        # adding J·xᵢ (not J·(xᵢ−xₐ)).
        @. ws.δy = y - ws.Fx
        mul!(ws.δy, ws.J, ws.x_iter, one(T), one(T))

        # Linearized Bayesian sub-problem — reuses ws.inner and `sol` buffers
        sub = BayesianLinearProblem(ws.J, ws.δy, xₐ, Sₐ, Sₑ)
        solve!(sol, sub, RodgersQR(), ws.inner)

        # δx = x_new − x_old, Rodgers convergence metric
        copyto!(ws.x_prev, ws.x_iter)
        copyto!(ws.x_iter, sol.x̂)
        @. ws.x_iter = clamp(ws.x_iter, prob.lower, prob.upper)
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
    end

    return _finalize_nonlinear!(sol, prob, ws, converged, iters_used)
end

# Re-linearize once at the accepted state. Besides making the residual exact,
# this ensures G, A, Ŝ, and tr(A) describe the final *undamped* retrieval
# rather than the preceding (or rejected) iteration.
function _finalize_nonlinear!(
    sol::InverseSolution{T},
    prob::NonlinearProblem,
    ws::NonlinearWorkspace,
    converged::Bool,
    iterations::Integer,
) where {T}
    xₐ, y, Sₐ, Sₑ = prob.xₐ, prob.y, prob.Sₐ, prob.Sₑ
    prob.F(ws.Fx, ws.x_iter)
    jacobian!(ws.J, prob.jacobian, prob.F, ws.x_iter, ws)
    @. ws.δy = y - ws.Fx
    mul!(ws.δy, ws.J, ws.x_iter, one(T), one(T))
    sub = BayesianLinearProblem(ws.J, ws.δy, xₐ, Sₐ, Sₑ)
    solve!(sol, sub, RodgersQR(), ws.inner)

    copyto!(sol.x̂, ws.x_iter)
    @. sol.r = ws.Fx - y
    sol.χ² = _reduced_chi2(sol.r, Sₑ, length(y), sol.dof)
    sol.converged = converged
    sol.iterations = iterations
    return sol
end

# Tiny helper: reduced χ² for any covariance type (delegates to diagnostics).
_reduced_chi2_solver(r, Sₑ, n, m) = _reduced_chi2(r, Sₑ, n, m)
