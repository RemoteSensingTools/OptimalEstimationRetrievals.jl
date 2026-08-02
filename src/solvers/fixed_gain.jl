"""
    FixedGainPlan

Precomputed Bayesian linear retrieval for repeated measurements with fixed
`K`, `Sₐ`, and `Sₑ`. Construct with [`prepare_fixed_gain`](@ref), then call
`solve(plan, y)` or allocation-conscious `solve!(solution, plan, y)`.

The estimator is evaluated as `x̂ = intercept + G*y`; no factorization is
performed during application. Posterior covariance, averaging kernel,
effective degrees of freedom, and information content are copied from the
fixed system while the measurement residual and reduced chi-square are
recomputed for each `y`.
"""
struct FixedGainPlan{T,KT,GT,ST,AT,FT}
    K::KT
    intercept::Vector{T}
    G::GT
    Ŝ::ST
    A::AT
    fe::FT
    dof::T
    info_content::T
end

"""
    prepare_fixed_gain(problem, algorithm=RodgersQR()) -> FixedGainPlan

Factor a [`BayesianLinearProblem`](@ref) once and retain its gain matrix and
posterior diagnostics for repeated measurements with the same forward model
and covariance matrices.
"""
function prepare_fixed_gain(
    prob::BayesianLinearProblem{T},
    algorithm::Union{RodgersQR,RodgersNormal}=RodgersQR(),
) where {T}
    solution = solve(prob, algorithm)
    intercept = similar(prob.xₐ)
    mul!(intercept, solution.G, prob.K * prob.xₐ)
    @. intercept = prob.xₐ - intercept
    fe = _whitening_for(prob.Sₑ, length(prob.y), T)
    return FixedGainPlan(
        prob.K,
        intercept,
        copy(solution.G),
        Symmetric(Matrix(solution.Ŝ)),
        copy(solution.A),
        fe,
        solution.dof,
        solution.info_content,
    )
end

function solve(plan::FixedGainPlan{T}, y::AbstractVector{T}) where {T}
    solution = InverseSolution{T}(length(y), size(plan.K, 2))
    return solve!(solution, plan, y)
end

function solve!(
    solution::InverseSolution{T},
    plan::FixedGainPlan{T},
    y::AbstractVector{T},
) where {T}
    n, m = size(plan.K)
    length(y) == n || throw(DimensionMismatch(
        "measurement has length $(length(y)); expected $n",
    ))
    length(solution.x̂) == m || throw(DimensionMismatch(
        "solution state has length $(length(solution.x̂)); expected $m",
    ))
    mul!(solution.x̂, plan.G, y)
    @. solution.x̂ += plan.intercept
    mul!(solution.r, plan.K, solution.x̂)
    @. solution.r -= y
    copyto!(parent(solution.Ŝ), plan.Ŝ)
    copyto!(solution.A, plan.A)
    copyto!(solution.G, plan.G)
    solution.dof = plan.dof
    solution.info_content = plan.info_content
    solution.χ² = _reduced_chi2_white(
        solution.r,
        plan.fe,
        n,
        plan.dof,
    )
    solution.iterations = 1
    solution.converged = true
    empty!(solution.convergence_history)
    return solution
end
