module OptimalEstimationRetrievalsNonNegLeastSquaresExt

using OptimalEstimationRetrievals
using NonNegLeastSquares
using LinearAlgebra

import OptimalEstimationRetrievals: solve, NNLS, LinearProblem, InverseSolution

function solve(prob::LinearProblem, ::NNLS)
    K, y, Sₑ = prob.K, prob.y, prob.Sₑ
    n, m = size(K)
    Kw, yw = _nnls_whiten(K, y, Sₑ)
    x̂ = nonneg_lsq(Kw, yw; alg=:fnnls)[:, 1]
    sol = InverseSolution(prob)
    copyto!(sol.x̂, x̂)
    r = K * x̂ - y
    copyto!(sol.r, r)
    sol.χ² = Sₑ === nothing ? dot(r, r) / max(n - m, 1) :
                              OptimalEstimationRetrievals._reduced_chi2(r, Sₑ, n, m)
    sol.iterations = 1
    sol.converged = true
    return sol
end

_nnls_whiten(K, y, ::Nothing) = (Matrix(K), Vector(y))
function _nnls_whiten(K, y, Sₑ::Diagonal)
    s = inv.(sqrt.(Sₑ.diag))
    return Diagonal(s) * K, s .* y
end
function _nnls_whiten(K, y, Sₑ::AbstractMatrix)
    C = cholesky(Symmetric(Matrix(Sₑ)))
    return C.L \ K, C.L \ y
end

end # module
