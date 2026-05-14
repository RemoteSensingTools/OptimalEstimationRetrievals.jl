"""
    jacobian!(J, method::FiniteDiffJacobian, F, x, ws)

Central finite differences. Each column `j` is computed as
`(F(x + h_j e_j) - F(x - h_j e_j)) / (2 h_j)`, with `h_j = step · max(|x_j|, 1)`.

Reuses `ws.jac_scratch` (length `m`) and `ws.Fx_pert` (length `n`) — does not
allocate after the first call.
"""
function jacobian!(J::AbstractMatrix, method::FiniteDiffJacobian, F,
                    x::AbstractVector, ws)
    n, m = size(J)
    length(x) == m || throw(DimensionMismatch("x has length $(length(x)), expected $m"))
    h_rel = method.step
    xpert = ws.jac_scratch
    Fpert = ws.Fx_pert
    copyto!(xpert, x)
    @inbounds for j in 1:m
        h = h_rel * max(abs(x[j]), one(eltype(x)))
        xpert[j] = x[j] + h
        F(Fpert, xpert)
        @views @. J[:, j] = Fpert
        xpert[j] = x[j] - h
        F(Fpert, xpert)
        @views @. J[:, j] = (J[:, j] - Fpert) / (2h)
        xpert[j] = x[j]
    end
    return J
end
