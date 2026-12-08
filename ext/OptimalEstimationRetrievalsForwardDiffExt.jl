module OptimalEstimationRetrievalsForwardDiffExt

using OptimalEstimationRetrievals
using ForwardDiff
using ForwardDiff: JacobianConfig, Chunk

import OptimalEstimationRetrievals: jacobian!, ForwardDiffJacobian

# Wrap a freshly-allocated `JacobianConfig` so the caller gets dual-number
# pre-allocation without exposing it as a public field.
function jacobian!(J::AbstractMatrix, ::ForwardDiffJacobian, F,
                    x::AbstractVector, ws)
    cfg = JacobianConfig(F, ws.Fx_pert, x)
    ForwardDiff.jacobian!(J, F, ws.Fx_pert, x, cfg)
    return J
end

end # module
