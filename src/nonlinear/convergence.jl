"""
    rodgers_d2(δx, Ŝ) -> Real

Compute Rodgers' iteration-convergence metric

```math
d_i^2 = δxᵀ Ŝ⁻¹ δx
```

where `δx = x_{i+1} - x_i` and `Ŝ` is the posterior covariance at iteration
`i`. The iteration is considered converged when `d_i² ≪ m`.
"""
function rodgers_d2(δx::AbstractVector, Ŝ::AbstractMatrix)
    Ŝinv_δx = Symmetric(Matrix(Ŝ)) \ Vector(δx)
    return dot(δx, Ŝinv_δx)
end

function rodgers_d2!(scratch::AbstractVector, δx::AbstractVector, Ŝ::AbstractMatrix)
    copyto!(scratch, δx)
    ldiv!(cholesky(Symmetric(Ŝ)), scratch)
    return dot(δx, scratch)
end
