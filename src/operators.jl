"""
    diff_operator(T, m, order)

Return the `order`-th finite-difference operator of size `(m - order) × m` as a
`SparseMatrixCSC{T}`. Used by smoothness-regularized Tikhonov solves.

Order 1 stencil: `[-1, 1]`. Order 2 stencil: `[1, -2, 1]`.
"""
function diff_operator(::Type{T}, m::Integer, order::Integer) where {T<:Real}
    order ∈ (1, 2) || throw(ArgumentError("order must be 1 or 2, got $order"))
    rows = m - order
    rows > 0 || throw(ArgumentError("state length $m too small for order $order"))
    if order == 1
        I = repeat(1:rows; inner=2)
        J = vec([i + k for k in 0:1, i in 1:rows])
        V = repeat(T[-1, 1], outer=rows)
    else
        I = repeat(1:rows; inner=3)
        J = vec([i + k for k in 0:2, i in 1:rows])
        V = repeat(T[1, -2, 1], outer=rows)
    end
    sparse(I, J, V, rows, m)
end

diff_operator(m::Integer, order::Integer) = diff_operator(Float64, m, order)
