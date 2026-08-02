function _covariance_diagonal(covariance::Diagonal, n, ::Type{T}) where {T}
    length(covariance.diag) == n || throw(DimensionMismatch(
        "covariance diagonal has length $(length(covariance.diag)); expected $n",
    ))
    return T.(covariance.diag)
end

function _covariance_diagonal(covariance::UniformScaling, n, ::Type{T}) where {T}
    return fill(T(covariance.λ), n)
end

function _block_covariance(
    linear_covariance::Union{Diagonal,UniformScaling},
    p,
    nonlinear_covariance::Union{Diagonal,UniformScaling},
    q,
    ::Type{T},
) where {T}
    return Diagonal(vcat(
        _covariance_diagonal(linear_covariance, p, T),
        _covariance_diagonal(nonlinear_covariance, q, T),
    ))
end

function _copy_covariance!(target, covariance::AbstractMatrix)
    size(target) == size(covariance) || throw(DimensionMismatch(
        "covariance has size $(size(covariance)); expected $(size(target))",
    ))
    copyto!(target, covariance)
    return target
end

function _copy_covariance!(target, covariance::UniformScaling)
    fill!(target, zero(eltype(target)))
    @inbounds for index in axes(target, 1)
        target[index, index] = covariance.λ
    end
    return target
end

function _block_covariance(
    linear_covariance,
    p,
    nonlinear_covariance,
    q,
    ::Type{T},
) where {T}
    covariance = zeros(T, p + q, p + q)
    _copy_covariance!(view(covariance, 1:p, 1:p), linear_covariance)
    _copy_covariance!(
        view(covariance, (p + 1):(p + q), (p + 1):(p + q)),
        nonlinear_covariance,
    )
    return covariance
end

function allocate_workspace(
    prob::SeparableNonlinearProblem{T},
    _strategy::AbstractNonlinearStrategy=GaussNewton(),
) where {T}
    n = length(prob.y)
    p = length(prob.linear_prior)
    q = length(prob.nonlinear_prior)
    design = Matrix{T}(undef, n, p)
    prob.design!(design, prob.nonlinear_initial)
    linear_problem = BayesianLinearProblem(
        design,
        prob.y,
        prob.linear_prior,
        prob.linear_covariance,
        prob.Sₑ,
    )
    linear_inner = allocate_workspace(linear_problem, RodgersQR())
    linear_solution = InverseSolution(linear_problem)
    joint_jacobian = Matrix{T}(undef, n, p + q)
    joint_prior = vcat(prob.linear_prior, prob.nonlinear_prior)
    joint_covariance = _block_covariance(
        prob.linear_covariance,
        p,
        prob.nonlinear_covariance,
        q,
        T,
    )
    joint_problem = BayesianLinearProblem(
        joint_jacobian,
        similar(prob.y),
        joint_prior,
        joint_covariance,
        prob.Sₑ,
    )
    joint_inner = allocate_workspace(joint_problem, RodgersQR())
    return SeparableWorkspace{
        T,
        typeof(linear_inner),
        typeof(joint_inner),
        typeof(joint_covariance),
    }(
        linear_inner,
        joint_inner,
        linear_solution,
        design,
        similar(design),
        Matrix{T}(undef, n, q),
        joint_jacobian,
        similar(prob.y),
        similar(prob.y),
        similar(prob.y),
        joint_prior,
        joint_covariance,
        Vector{T}(undef, p + q),
        Vector{T}(undef, p + q),
        Vector{T}(undef, p + q),
        Vector{T}(undef, p + q),
        Vector{T}(undef, p + q),
        similar(prob.nonlinear_initial),
    )
end

function solve(
    prob::SeparableNonlinearProblem,
    strategy::AbstractNonlinearStrategy=GaussNewton(),
)
    workspace = allocate_workspace(prob, strategy)
    solution = InverseSolution(prob)
    return solve!(solution, prob, strategy, workspace)
end

function _solve_linear_state!(workspace, prob, nonlinear_state)
    prob.design!(workspace.design, nonlinear_state)
    linear_problem = BayesianLinearProblem(
        workspace.design,
        prob.y,
        prob.linear_prior,
        prob.linear_covariance,
        prob.Sₑ,
    )
    solve!(
        workspace.linear_solution,
        linear_problem,
        RodgersQR(),
        workspace.linear_inner,
    )
    return workspace.linear_solution.x̂
end

function _separable_nonlinear_jacobian!(workspace, prob, nonlinear_state, coefficients)
    if prob.nonlinear_jacobian !== nothing
        prob.nonlinear_jacobian(
            workspace.nonlinear_jacobian,
            nonlinear_state,
            coefficients,
        )
        return workspace.nonlinear_jacobian
    end
    copyto!(workspace.nonlinear_scratch, nonlinear_state)
    @inbounds for index in eachindex(nonlinear_state)
        step = prob.finite_difference_step *
            max(abs(nonlinear_state[index]), one(eltype(nonlinear_state)))
        workspace.nonlinear_scratch[index] = nonlinear_state[index] + step
        prob.design!(workspace.perturbed_design, workspace.nonlinear_scratch)
        mul!(workspace.perturbed_model, workspace.perturbed_design, coefficients)
        copyto!(
            view(workspace.nonlinear_jacobian, :, index),
            workspace.perturbed_model,
        )
        workspace.nonlinear_scratch[index] = nonlinear_state[index] - step
        prob.design!(workspace.perturbed_design, workspace.nonlinear_scratch)
        mul!(workspace.perturbed_model, workspace.perturbed_design, coefficients)
        @views @. workspace.nonlinear_jacobian[:, index] =
            (workspace.nonlinear_jacobian[:, index] -
             workspace.perturbed_model) / (2step)
        workspace.nonlinear_scratch[index] = nonlinear_state[index]
    end
    return workspace.nonlinear_jacobian
end

function _fill_separable_linearization!(workspace, prob, state)
    p = length(prob.linear_prior)
    coefficients = view(state, 1:p)
    nonlinear_state = view(state, (p + 1):length(state))
    prob.design!(workspace.design, nonlinear_state)
    mul!(workspace.model, workspace.design, coefficients)
    _separable_nonlinear_jacobian!(
        workspace,
        prob,
        nonlinear_state,
        coefficients,
    )
    workspace.joint_jacobian[:, 1:p] .= workspace.design
    workspace.joint_jacobian[:, (p + 1):end] .=
        workspace.nonlinear_jacobian
    @. workspace.effective_measurement = prob.y - workspace.model
    mul!(
        workspace.effective_measurement,
        workspace.joint_jacobian,
        state,
        one(eltype(state)),
        one(eltype(state)),
    )
    return workspace
end

function _separable_cost(workspace, prob, state)
    p = length(prob.linear_prior)
    coefficients = view(state, 1:p)
    nonlinear_state = view(state, (p + 1):length(state))
    prob.design!(workspace.perturbed_design, nonlinear_state)
    mul!(workspace.perturbed_model, workspace.perturbed_design, coefficients)
    @. workspace.perturbed_model -= prob.y
    measurement = _quadratic_cost(workspace.perturbed_model, prob.Sₑ)
    @. workspace.state_step[1:p] = coefficients - prob.linear_prior
    @. workspace.state_step[(p + 1):end] =
        nonlinear_state - prob.nonlinear_prior
    return measurement +
        _quadratic_cost(view(workspace.state_step, 1:p), prob.linear_covariance) +
        _quadratic_cost(
            view(workspace.state_step, (p + 1):length(state)),
            prob.nonlinear_covariance,
        )
end

function _strategy_lambda(strategy::GaussNewton, ::Type{T}) where {T}
    return zero(T)
end

function _strategy_lambda(strategy::LevenbergMarquardt, ::Type{T}) where {T}
    return T(strategy.λ_init)
end

function solve!(
    solution::InverseSolution{T},
    prob::SeparableNonlinearProblem{T},
    strategy::AbstractNonlinearStrategy,
    workspace::SeparableWorkspace{T},
) where {T}
    p = length(prob.linear_prior)
    q = length(prob.nonlinear_prior)
    max_iter = strategy.max_iter
    tolerance = T(strategy.tol)
    λ = _strategy_lambda(strategy, T)
    copyto!(view(workspace.state, (p + 1):(p + q)), prob.nonlinear_initial)
    coefficients = _solve_linear_state!(
        workspace,
        prob,
        prob.nonlinear_initial,
    )
    copyto!(view(workspace.state, 1:p), coefficients)
    empty!(solution.convergence_history)
    converged = false
    iterations = max_iter
    current_cost = _separable_cost(workspace, prob, workspace.state)

    for iteration in 1:max_iter
        _fill_separable_linearization!(workspace, prob, workspace.state)
        joint_problem = BayesianLinearProblem(
            workspace.joint_jacobian,
            workspace.effective_measurement,
            workspace.joint_prior,
            workspace.joint_covariance,
            prob.Sₑ,
        )
        solve!(
            solution,
            joint_problem,
            RodgersQR(),
            workspace.joint_inner,
        )
        copyto!(workspace.proposed_state, solution.x̂)
        if strategy isa LevenbergMarquardt
            relaxation = inv(one(T) + λ)
            @. workspace.proposed_state = workspace.state +
                relaxation * (workspace.proposed_state - workspace.state)
        end
        @views @. workspace.proposed_state[(p + 1):(p + q)] = clamp(
            workspace.proposed_state[(p + 1):(p + q)],
            prob.lower,
            prob.upper,
        )
        proposed_coefficients = _solve_linear_state!(
            workspace,
            prob,
            view(workspace.proposed_state, (p + 1):(p + q)),
        )
        copyto!(view(workspace.proposed_state, 1:p), proposed_coefficients)
        proposed_cost = _separable_cost(workspace, prob, workspace.proposed_state)
        accepted = strategy isa GaussNewton || proposed_cost <= current_cost
        if accepted
            copyto!(workspace.previous_state, workspace.state)
            copyto!(workspace.state, workspace.proposed_state)
            current_cost = proposed_cost
            strategy isa LevenbergMarquardt && (λ *= T(strategy.λ_down))
            @. workspace.state_step = workspace.state - workspace.previous_state
            d2 = rodgers_d2!(
                workspace.state_metric_scratch,
                workspace.state_step,
                solution.Ŝ,
            )
            push!(solution.convergence_history, d2)
            if d2 < tolerance * (p + q)
                converged = true
                iterations = iteration
                break
            end
        else
            λ *= T(strategy.λ_up)
            λ > T(1e12) && break
        end
    end

    final_coefficients = _solve_linear_state!(
        workspace,
        prob,
        view(workspace.state, (p + 1):(p + q)),
    )
    copyto!(view(workspace.state, 1:p), final_coefficients)
    _fill_separable_linearization!(workspace, prob, workspace.state)
    joint_problem = BayesianLinearProblem(
        workspace.joint_jacobian,
        workspace.effective_measurement,
        workspace.joint_prior,
        workspace.joint_covariance,
        prob.Sₑ,
    )
    solve!(solution, joint_problem, RodgersQR(), workspace.joint_inner)
    copyto!(solution.x̂, workspace.state)
    mul!(workspace.model, workspace.design, final_coefficients)
    @. solution.r = workspace.model - prob.y
    solution.χ² = _reduced_chi2(
        solution.r,
        prob.Sₑ,
        length(prob.y),
        solution.dof,
    )
    solution.iterations = iterations
    solution.converged = converged
    return solution
end
