module OptimalEstimationRetrievalsJuMPExt

using OptimalEstimationRetrievals
using JuMP
using OSQP
using LinearAlgebra

import OptimalEstimationRetrievals: solve, BoxConstrained, LinearProblem, InverseSolution

function solve(prob::LinearProblem, alg::BoxConstrained)
    K, y, Sₑ = prob.K, prob.y, prob.Sₑ
    n, m = size(K)
    Kw, yw = _box_whiten(K, y, Sₑ)

    lo = _expand_bound(alg.lo, m)
    hi = _expand_bound(alg.hi, m)

    model = Model(OSQP.Optimizer)
    set_silent(model)
    set_optimizer_attribute(model, "eps_abs", 1.0e-9)
    set_optimizer_attribute(model, "eps_rel", 1.0e-9)
    set_optimizer_attribute(model, "max_iter", 50_000)

    @variable(model, lo[i] <= x[i = 1:m] <= hi[i])
    H = Kw' * Kw                # m × m
    f = -Kw' * yw               # m
    @objective(model, Min, 0.5 * x' * H * x + f' * x)
    optimize!(model)
    x̂ = value.(x)

    sol = InverseSolution(prob)
    copyto!(sol.x̂, x̂)
    r = K * x̂ - y
    copyto!(sol.r, r)
    sol.χ² = Sₑ === nothing ? dot(r, r) / max(n - m, 1) :
                              OptimalEstimationRetrievals._reduced_chi2(r, Sₑ, n, m)
    sol.iterations = 1
    sol.converged = (termination_status(model) ∈ (MOI.OPTIMAL,
                                                   MOI.ALMOST_OPTIMAL,
                                                   MOI.LOCALLY_SOLVED))
    return sol
end

_box_whiten(K, y, ::Nothing) = (Matrix(K), Vector(y))
function _box_whiten(K, y, Sₑ::Diagonal)
    s = inv.(sqrt.(Sₑ.diag))
    return Diagonal(s) * K, s .* y
end
function _box_whiten(K, y, Sₑ::AbstractMatrix)
    C = cholesky(Symmetric(Matrix(Sₑ)))
    return C.L \ K, C.L \ y
end

_expand_bound(b::Real, m) = fill(float(b), m)
_expand_bound(b::AbstractVector, m) = collect(b)

end # module
