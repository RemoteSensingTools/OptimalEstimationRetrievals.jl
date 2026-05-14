"""
    jacobian!(J, method, F, x, ws)

Compute the Jacobian of `F` at `x` and write it into `J` (size `n × m`).
The interface dispatches on `method::AbstractJacobianMethod`:

- [`AnalyticJacobian`](@ref) → calls the user-supplied `J!`
- [`FiniteDiffJacobian`](@ref) → central finite differences (built-in)
- `ForwardDiffJacobian` → forward-mode AD via the `ForwardDiff` extension

`ws` is the nonlinear workspace; specific Jacobian methods may use its scratch
fields (`ws.jac_scratch`, `ws.Fx_pert`).
"""
function jacobian! end

function jacobian!(J::AbstractMatrix, method::AnalyticJacobian, F, x::AbstractVector, _ws)
    method.J!(J, x)
    return J
end
