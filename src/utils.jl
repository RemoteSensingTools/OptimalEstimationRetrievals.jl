"""
    sqrt_inv_chol!(L, S)

In-place: factor `S = Lᵀ L` via Cholesky and overwrite `L` with the inverse of
the lower-triangular factor. After return, `L` is `S^{-1/2}` (i.e. `Lᵀ L = S⁻¹`).
"""
function sqrt_inv_chol!(dest::AbstractMatrix, S::AbstractMatrix)
    copyto!(dest, S)
    chol = cholesky!(Symmetric(dest))
    copyto!(dest, inv(chol.L))
    return dest
end

"""
    sqrt_inv!(dest, S::Diagonal)

Fast path: when `S` is diagonal, `S^{-1/2}` is also diagonal with entries
`1 / √S[i,i]`. Writes the diagonal entries into the length-`size(S,1)` vector
`dest` and returns it.
"""
function sqrt_inv!(dest::AbstractVector, S::Diagonal)
    @inbounds @simd for i in eachindex(dest)
        dest[i] = inv(sqrt(S.diag[i]))
    end
    return dest
end

"""
    scaled_columns!(C, D::Diagonal, A)

Compute `C = D * A` where `D::Diagonal` (rows of `A` scaled by `D.diag`),
without allocating. Faster than `mul!(C, D, A)` for small problems on some BLAS.
"""
function scaled_columns!(C::AbstractMatrix, D::Diagonal, A::AbstractMatrix)
    @inbounds for j in axes(A, 2)
        @simd for i in axes(A, 1)
            C[i, j] = D.diag[i] * A[i, j]
        end
    end
    return C
end

"""
    scaled_columns!(C, d::AbstractVector, A)

`C[i,j] = d[i] * A[i,j]`, broadcast row-wise.
"""
function scaled_columns!(C::AbstractMatrix, d::AbstractVector, A::AbstractMatrix)
    @inbounds for j in axes(A, 2)
        @simd for i in axes(A, 1)
            C[i, j] = d[i] * A[i, j]
        end
    end
    return C
end

"""
    apply_sqrt_inv!(out, S, x)

Compute `out = S^{-1/2} * x` in place using a Cholesky factorization. The
implementation dispatches on `S` so that `Diagonal` covariances skip the
factorization entirely.
"""
function apply_sqrt_inv!(out::AbstractVecOrMat, S::Diagonal, x::AbstractVecOrMat)
    @inbounds for I in CartesianIndices(x)
        out[I] = x[I] / sqrt(S.diag[I[1]])
    end
    return out
end

function apply_sqrt_inv!(out::AbstractVecOrMat, S::AbstractMatrix, x::AbstractVecOrMat)
    C = cholesky(Symmetric(S))
    copyto!(out, x)
    ldiv!(C.L, out)
    return out
end
