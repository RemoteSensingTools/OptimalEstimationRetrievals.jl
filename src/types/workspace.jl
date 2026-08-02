"""
    AbstractWorkspace

Per-algorithm preallocated buffers reused across `solve!` calls (and across
iterations in nonlinear loops). Construct with [`allocate_workspace`](@ref).
"""
abstract type AbstractWorkspace end

"""
    allocate_workspace(prob, alg) -> AbstractWorkspace

Allocate algorithm-specific scratch space sized for `prob`. The returned
workspace can be passed to [`solve!`](@ref) repeatedly with no further
allocations beyond what factorizations require internally.
"""
function allocate_workspace end

# ---------- Linear LSQ ----------

struct LinearLSQWorkspace{T} <: AbstractWorkspace
    Kw::Matrix{T}
    yw::Vector{T}
    Δx̂::Vector{T}
    r::Vector{T}
end

function allocate_workspace(prob::LinearProblem{T}, _alg=nothing) where {T}
    n, m = size(prob.K)
    LinearLSQWorkspace{T}(
        prob.Sₑ === nothing ? prob.K : similar(prob.K),
        similar(prob.y),
        Vector{T}(undef, m),
        Vector{T}(undef, n),
    )
end

# ---------- Rodgers shared buffers ----------

# `WhiteningFactor{T}` is constructed once at workspace allocation and reused
# across solve calls. `Diagonal` covariances store the inverse square root of
# the diagonal entries; general covariances store the lower-triangular Cholesky
# factor `L` such that `L Lᵀ = S`.
struct WhiteningFactor{T,F}
    rep::F
end

WhiteningFactor(S::Diagonal{T}) where {T<:Real} =
    WhiteningFactor{T,Vector{T}}(inv.(sqrt.(S.diag)))

function WhiteningFactor(S::AbstractMatrix{T}) where {T<:Real}
    L = cholesky(Symmetric(Matrix(S))).L
    WhiteningFactor{T,LowerTriangular{T,Matrix{T}}}(LowerTriangular(Matrix(L)))
end

WhiteningFactor(S::UniformScaling, n::Integer, ::Type{T}) where {T<:Real} =
    WhiteningFactor(Diagonal(fill(T(S.λ), n)))

WhiteningFactor(S::UniformScaling, n::Integer) =
    WhiteningFactor(S, n, Float64)

struct RodgersQRWorkspace{T,FE,FA} <: AbstractWorkspace
    lhs::Matrix{T}
    rhs::Vector{T}
    fe::WhiteningFactor{T,FE}
    fa::WhiteningFactor{T,FA}
    R_inv::Matrix{T}
    Ŝ::Matrix{T}
    SeInvK::Matrix{T}
    KtSeInvK::Matrix{T}
    A::Matrix{T}
    G::Matrix{T}
    Δx̂::Vector{T}
    r::Vector{T}
    Kx::Vector{T}
    δy::Vector{T}
end

function allocate_workspace(prob::BayesianLinearProblem{T}, ::RodgersQR) where {T}
    n, m = size(prob.K)
    fe = _whitening_for(prob.Sₑ, n, T)
    fa = _whitening_for(prob.Sₐ, m, T)
    RodgersQRWorkspace{T,typeof(fe.rep),typeof(fa.rep)}(
        Matrix{T}(undef, n + m, m), Vector{T}(undef, n + m),
        fe, fa,
        Matrix{T}(undef, m, m), Matrix{T}(undef, m, m),
        Matrix{T}(undef, n, m), Matrix{T}(undef, m, m),
        Matrix{T}(undef, m, m), Matrix{T}(undef, m, n),
        Vector{T}(undef, m), Vector{T}(undef, n),
        Vector{T}(undef, n), Vector{T}(undef, n),
    )
end

_whitening_for(S, n) = WhiteningFactor(S)
_whitening_for(S::UniformScaling, n) = WhiteningFactor(S, n)
_whitening_for(S, n, ::Type{T}) where {T} = WhiteningFactor(S)
_whitening_for(S::UniformScaling, n, ::Type{T}) where {T} =
    WhiteningFactor(S, n, T)

struct RodgersNormalWorkspace{T} <: AbstractWorkspace
    SeInvK::Matrix{T}
    KtSeInv::Matrix{T}
    KtSeInvK::Matrix{T}
    M::Matrix{T}
    Sₐ_inv::Matrix{T}
    Ŝ::Matrix{T}
    A::Matrix{T}
    G::Matrix{T}
    Δx̂::Vector{T}
    r::Vector{T}
    δy::Vector{T}
    rhs::Vector{T}
    Kx::Vector{T}
end

function allocate_workspace(prob::BayesianLinearProblem{T}, ::RodgersNormal) where {T}
    n, m = size(prob.K)
    RodgersNormalWorkspace{T}(
        Matrix{T}(undef, n, m), Matrix{T}(undef, m, n),
        Matrix{T}(undef, m, m), Matrix{T}(undef, m, m),
        _materialize_inv(prob.Sₐ, m, T),
        Matrix{T}(undef, m, m), Matrix{T}(undef, m, m), Matrix{T}(undef, m, n),
        Vector{T}(undef, m), Vector{T}(undef, n),
        Vector{T}(undef, n), Vector{T}(undef, m), Vector{T}(undef, n),
    )
end

_materialize_inv(S::Diagonal{T}, m, ::Type{T}) where {T} =
    Matrix{T}(Diagonal(inv.(S.diag)))
_materialize_inv(S::AbstractMatrix, m, ::Type{T}) where {T} =
    Matrix{T}(inv(Symmetric(Matrix{T}(S))))
_materialize_inv(S::UniformScaling, m, ::Type{T}) where {T} =
    Matrix{T}(I, m, m) ./ T(S.λ)

# ---------- Tikhonov L2 ----------

struct TikhonovL2Workspace{T} <: AbstractWorkspace
    lhs::Matrix{T}
    rhs::Vector{T}
    Δx̂::Vector{T}
    r::Vector{T}
end

# ---------- Tikhonov Smoothness ----------

struct TikhonovSmoothnessWorkspace{T,L<:AbstractMatrix{T}} <: AbstractWorkspace
    lhs::Matrix{T}
    rhs::Vector{T}
    L::L
    Δx̂::Vector{T}
    r::Vector{T}
end

# ---------- Nonlinear iteration ----------

struct NonlinearWorkspace{T,W<:AbstractWorkspace} <: AbstractWorkspace
    inner::W
    J::Matrix{T}
    Fx::Vector{T}
    δy::Vector{T}
    x_iter::Vector{T}
    x_prev::Vector{T}
    state_step::Vector{T}
    state_metric_scratch::Vector{T}
    jac_scratch::Vector{T}
    Fx_pert::Vector{T}
end

struct SeparableWorkspace{
    T,
    LW<:AbstractWorkspace,
    JW<:AbstractWorkspace,
    JC,
} <:
       AbstractWorkspace
    linear_inner::LW
    joint_inner::JW
    linear_solution::InverseSolution{T}
    design::Matrix{T}
    perturbed_design::Matrix{T}
    nonlinear_jacobian::Matrix{T}
    joint_jacobian::Matrix{T}
    model::Vector{T}
    perturbed_model::Vector{T}
    effective_measurement::Vector{T}
    joint_prior::Vector{T}
    joint_covariance::JC
    state::Vector{T}
    previous_state::Vector{T}
    proposed_state::Vector{T}
    state_step::Vector{T}
    state_metric_scratch::Vector{T}
    nonlinear_scratch::Vector{T}
end
