"""Per-sounding outcome of a separable MAP batch fit."""
@enum BatchFitStatus::UInt8 begin
    BatchActive
    BatchConverged
    BatchIterationLimit
    BatchRankDeficient
    BatchNoMeasurements
    BatchInvalidModel
    BatchNoDescent
end

function _batch_each!(f, reference::Matrix, args...)
    for b in axes(reference, 2)
        f(b, args...)
    end
    return nothing
end

@inline _usable(y, σ) = isfinite(y) && isfinite(σ) && σ > zero(σ)

# Scaled, twice-orthogonalized modified Gram-Schmidt on the augmented
# measurement/prior matrix. Squaring its condition number loses weak states.
@inline function _batch_qr!(b, Q, R, scales, rhs, x, rows, cols, ranktol)
    T = eltype(Q)
    @inbounds for j in 1:cols
        scale = zero(T)
        for i in 1:rows
            scale = max(scale, abs(Q[i,j,b]))
        end
        isfinite(scale) || return BatchInvalidModel
        iszero(scale) && return BatchRankDeficient
        scales[j,b] = scale
        for i in 1:rows
            Q[i,j,b] /= scale
        end
        for k in 1:j-1
            R[k,j,b] = zero(T)
        end
        for pass in 1:2
            for k in 1:j-1
                v = zero(T)
                for i in 1:rows
                    v += Q[i,k,b] * Q[i,j,b]
                end
                R[k,j,b] += v
                for i in 1:rows
                    Q[i,j,b] -= v * Q[i,k,b]
                end
            end
        end
        norm2 = zero(T)
        for i in 1:rows
            norm2 += abs2(Q[i,j,b])
        end
        d = sqrt(norm2)
        isfinite(d) || return BatchInvalidModel
        d > ranktol || return BatchRankDeficient
        R[j,j,b] = d
        v = zero(T)
        for i in 1:rows
            Q[i,j,b] /= d
            v += Q[i,j,b] * rhs[i,b]
        end
        x[j,b] = v
    end
    @inbounds for j in cols:-1:1
        v = x[j,b]
        for k in j+1:cols
            v -= R[j,k,b] * x[k,b]
        end
        x[j,b] = v / R[j,j,b]
    end
    @inbounds for j in 1:cols
        x[j,b] /= scales[j,b]
        isfinite(x[j,b]) || return BatchInvalidModel
    end
    return BatchActive
end

# With offset=0 solve exact conditional coefficients. With offset=p solve
# the joint local increment in linear-then-nonlinear coordinates.
function _batch_factor!(b, J, y, σ, prior, priorσ, state, fitted,
                        Q, R, scales, rhs, x, outcome, offset, ranktol)
    T = eltype(J)
    n, cols = size(J,1), size(J,2)
    count = 0
    @inbounds for i in 1:n
        good = _usable(y[i,b], σ[i,b])
        count += good
        if good && offset != 0
            rhs[i,b] = (y[i,b] - fitted[i,b]) / σ[i,b]
        else
            rhs[i,b] = good ? y[i,b] / σ[i,b] : zero(T)
        end
        for j in 1:cols
            Q[i,j,b] = good ? J[i,j,b] / σ[i,b] : zero(T)
        end
    end
    if count == 0
        @inbounds outcome[b] = BatchNoMeasurements
        return
    end
    @inbounds for j in 1:cols
        precision_root = inv(priorσ[j,b])
        rhs[n+j,b] = (offset == 0 ? prior[j,b] : prior[j,b]-state[j,b]) * precision_root
        for k in 1:cols
            Q[n+j,k,b] = j == k ? precision_root : zero(T)
        end
    end
    @inbounds outcome[b] = _batch_qr!(b, Q, R, scales, rhs, x, n+cols, cols, ranktol)
    return
end

function _batch_project!(b, D, y, σ, prior, priorσ, theta, linear, outcome, fitted, cost)
    T = eltype(D)
    @inbounds if outcome[b] != BatchActive
        cost[b] = T(Inf)
        return
    end
    p = size(D,2)
    total = zero(T)
    @inbounds for i in axes(D,1)
        value = zero(T)
        for j in 1:p
            value += D[i,j,b] * linear[j,b]
        end
        fitted[i,b] = value
        if _usable(y[i,b], σ[i,b])
            total += abs2((value-y[i,b]) / σ[i,b])
        end
    end
    @inbounds for j in axes(prior,1)
        v = j <= p ? linear[j,b] : theta[j-p,b]
        total += abs2((v-prior[j,b]) / priorσ[j,b])
    end
    @inbounds cost[b] = total
    @inbounds if !isfinite(total)
        outcome[b] = BatchInvalidModel
    end
    return
end

function _batch_difference!(b, J, plus, minus, θplus, θminus, linear, k)
    p = size(plus,2)
    @inbounds for i in axes(plus,1)
        d = zero(eltype(J))
        for j in 1:p
            d += (plus[i,j,b] - minus[i,j,b]) * linear[j,b]
        end
        J[i,p+k,b] = d / (θplus[k,b] - θminus[k,b])
    end
    return
end

function _batch_accept!(b, state, fitted, cost, status, iterations, accepted, delta,
                        candidateθ, linear, candidatefit, candidatecost, outcome,
                        J, σ, y, priorσ, iteration, tol, safeguard, cost_tolerance, last_trial)
    @inbounds if status[b] != BatchActive || accepted[b] || outcome[b] != BatchActive
        return
    end
    T = eltype(state)
    @inbounds accepted_cost = !safeguard || candidatecost[b] <=
        cost[b] + cost_tolerance * max(one(T), abs(cost[b]))
    # Match the scalar safeguarded solver: after exhausting the trial steps
    # a tiny final increment can certify stationarity at the current state.
    !accepted_cost && !last_trial && return
    p = size(linear,1)
    d2 = zero(T)
    @inbounds for j in axes(state,1)
        v = j <= p ? linear[j,b] : candidateθ[j-p,b]
        delta[j,b] = v - state[j,b]
        d2 += abs2(delta[j,b] / priorσ[j,b])
        accepted_cost && (state[j,b] = v)
    end
    @inbounds for i in axes(J,1)
        if _usable(y[i,b],σ[i,b])
            step = zero(T)
            for j in axes(state,1)
                step += J[i,j,b] * delta[j,b]
            end
            d2 += abs2(step / σ[i,b])
        end
        accepted_cost && (fitted[i,b] = candidatefit[i,b])
    end
    @inbounds begin
        accepted_cost && (cost[b] = candidatecost[b])
        iterations[b] = iteration
        accepted[b] = accepted_cost
        if d2 <= tol * size(state,1)
            status[b] = BatchConverged
        end
    end
    return
end

function _batch_posterior!(b, status, outcome, R, scales, invR, cov, ak, priorσ)
    T = eltype(R)
    @inbounds if !(status[b] in (BatchConverged, BatchIterationLimit, BatchNoDescent))
        return
    end
    @inbounds if outcome[b] != BatchActive
        status[b] = outcome[b]
        return
    end
    s = size(R,1)
    @inbounds for j in 1:s
        for i in s:-1:1
            v = T(i == j)
            for k in i+1:s
                v -= R[i,k,b] * invR[k,j,b]
            end
            invR[i,j,b] = v / R[i,i,b]
        end
    end
    @inbounds for j in 1:s, i in 1:s
        v = zero(T)
        for k in max(i,j):s
            v += invR[i,k,b] * invR[j,k,b]
        end
        posterior = (v / scales[i,b]) / scales[j,b]
        cov[i,j,b] = posterior
        ak[i,j,b] = T(i==j) - (posterior / priorσ[j,b]) / priorσ[j,b]
    end
    return
end

"""
    solve_batch(design!, y, noise, linear_prior, linear_sigma, nonlinear_prior,
                nonlinear_sigma; initial=nonlinear_prior, max_iter=12,
                tol=1e-5, relstep=cbrt(eps(eltype(y))), max_backtracks=8,
                cost_tolerance=1e-6, step_reduction=0.5, ranktol=32eps(eltype(y)), lower=nothing, upper=nothing,
                steps=nothing, strategy=:safeguarded)

Fit independent separable models `y ≈ design(θ)*c` with diagonal Gaussian
noise and priors. Each matrix has one column per sounding. The model callback
fills `D[channel,coefficient,sounding]` via `design!(D, θ)`. It must accept
arbitrary batch sizes, evaluate the whole batch on the selected backend, and
support finite differences in the nonlinear coordinates. Optional nonlinear
lower and upper bounds are state-by-sounding matrices. Differences are clipped
to these bounds, becoming one-sided at endpoints. Supply absolute finite-
difference steps as a vector or state-by-sounding matrix with `steps`.
`strategy=:safeguarded` backtracks uphill steps; `:gauss_newton` accepts
the first finite proposal. Local covariance at a bound is unconstrained.

An infinite prior standard deviation leaves that coordinate free. Nonfinite
measurements and nonpositive/nonfinite noise are masked. Nonfinite model
values on included observations and deficient augmented Jacobians fail the
affected sounding. `ranktol` applies after column equilibration.

Outputs remain on the input backend. `state` stacks linear and nonlinear
states. `covariance` and `averaging_kernel` contain all cross terms in these
coordinates. The cost includes measurement and prior terms. Inspect `status`
for each sounding. Supported arrays are Matrix and CUDA.CuMatrix.
"""
function solve_batch(design!, y::AbstractMatrix{T}, noise::AbstractMatrix{T},
                     linear_prior::AbstractMatrix{T}, linear_sigma::AbstractMatrix{T},
                     nonlinear_prior::AbstractMatrix{T}, nonlinear_sigma::AbstractMatrix{T};
                     initial=nonlinear_prior, max_iter::Int=12, tol=1e-5,
                     relstep=cbrt(eps(T)), max_backtracks::Int=8, ranktol=32eps(T),
                     cost_tolerance=1e-6, step_reduction=0.5,
                     lower=nothing, upper=nothing, steps=nothing, strategy=:safeguarded,
                     ) where {T<:AbstractFloat}
    n, batch = size(y)
    size(noise) == size(y) || throw(DimensionMismatch("noise and measurement sizes differ"))
    p, q = size(linear_prior,1), size(nonlinear_prior,1)
    s = p + q
    n > 0 && batch > 0 && p > 0 || throw(ArgumentError("empty batch, spectrum, or linear state"))
    size(linear_prior) == size(linear_sigma) == (p,batch) || throw(DimensionMismatch("linear prior size"))
    size(nonlinear_prior) == size(nonlinear_sigma) == size(initial) == (q,batch) ||
        throw(DimensionMismatch("nonlinear prior/initial sizes differ"))
    max_iter > 0 && max_backtracks >= 0 || throw(ArgumentError("invalid iteration limits"))
    all(v -> isfinite(v) && v > 0, (tol,relstep,ranktol)) || throw(ArgumentError("invalid tolerances"))
    prior = vcat(linear_prior, nonlinear_prior)
    priorσ = vcat(linear_sigma, nonlinear_sigma)
    all(isfinite, prior) && all(isfinite, initial) && all(>(zero(T)), priorσ) ||
        throw(ArgumentError("priors/initial states must be finite and prior standard deviations positive"))

    isfinite(cost_tolerance) && cost_tolerance >= 0 || throw(ArgumentError("invalid cost tolerance"))
    0 < step_reduction < 1 || throw(ArgumentError("invalid backtrack step reduction"))
    safeguard = strategy === :safeguarded
    safeguard || strategy === :gauss_newton || throw(ArgumentError("unknown strategy $strategy"))
    function bounds(input, fallback)
        result = similar(y, T, (q,batch))
        isnothing(input) && return fill!(result, fallback)
        size(input) == (q,batch) || throw(DimensionMismatch("nonlinear bound size"))
        return copyto!(result, input)
    end
    lo, hi = bounds(lower,T(-Inf)), bounds(upper,T(Inf))
    all(lo .< hi) && all(lo .<= initial) && all(initial .<= hi) ||
        throw(ArgumentError("bounds must be ordered and enclose the initial state"))
    h = similar(y, T, (q,batch))
    if steps isa AbstractVector
        length(steps) == q || throw(DimensionMismatch("nonlinear finite difference steps"))
        axissteps = copyto!(similar(y,T,(q,)), steps)
        h .= reshape(axissteps,q,1)
    elseif steps !== nothing
        size(steps) == (q,batch) || throw(DimensionMismatch("nonlinear finite difference steps"))
        copyto!(h,steps)
    end
    if steps !== nothing
        all(x -> isfinite(x) && x > zero(T), h) || throw(ArgumentError("invalid finite difference step"))
    end

    alloc(dims...) = similar(y,T,dims)
    D = alloc(n,p,batch)
    Dplus, Dminus = similar(D), similar(D)
    J = alloc(n,s,batch)
    Q = alloc(n+s,s,batch)
    R = alloc(s,s,batch)
    scales, rhs = alloc(s,batch), alloc(n+s,batch)
    x = alloc(s,batch)
    linear = view(x,1:p,:)
    state = alloc(s,batch)
    fill!(state,T(NaN))
    θ = copy(initial)
    θplus, θminus = similar(θ), similar(θ)
    fitted, candidatefit = similar(y), similar(y)
    fill!(fitted,T(NaN))
    cost, candidatecost = alloc(batch), alloc(batch)
    status = similar(y,BatchFitStatus,(batch,))
    outcome = similar(status)
    iterations = fill!(similar(y,Int32,(batch,)),0)
    accepted = similar(y,Bool,(batch,))
    proposal, delta = alloc(q,batch), similar(state)
    function project!(design, trial, prediction, objective)
        _batch_each!(_batch_factor!, y, design, y, noise, prior, priorσ, state, fitted,
                     Q, R, scales, rhs, x, outcome, 0, T(ranktol))
        _batch_each!(_batch_project!, y, design, y, noise, prior, priorσ, trial,
                     linear, outcome, prediction, objective)
    end
    function linearize!()
        design!(D, θ)
        copyto!(view(J,:,1:p,:), D)
        if steps === nothing
            @. h = T(relstep)*max(one(T),abs(θ))
        end
        for k in 1:q
            copyto!(θplus,θ)
            copyto!(θminus,θ)
            @views @. θplus[k,:] = min(hi[k,:], θ[k,:] + h[k,:])
            @views @. θminus[k,:] = max(lo[k,:], θ[k,:] - h[k,:])
            design!(Dplus,θplus)
            design!(Dminus,θminus)
            _batch_each!(_batch_difference!, y, J, Dplus, Dminus, θplus, θminus,
                         view(state,1:p,:), k)
        end
        _batch_each!(_batch_factor!, y, J, y, noise, prior, priorσ, state, fitted,
                     Q, R, scales, rhs, x, outcome, p, T(ranktol))
    end
    design!(D,θ)
    project!(D, θ, fitted, cost)
    copyto!(status,outcome)
    statusrow = reshape(status,1,batch)
    @views @. state[1:p,:] = ifelse(statusrow == BatchActive, linear, T(NaN))
    copyto!(view(state,p+1:s,:),θ)
    if q == 0
        @. status = ifelse(status == BatchActive, BatchConverged, status)
    end
    for iteration in 1:max_iter
        any(==(BatchActive),status) || break
        @. iterations = ifelse(status == BatchActive, Int32(iteration), iterations)
        linearize!()
        @. status = ifelse(status == BatchActive, outcome, status)
        @views @. proposal = ifelse(statusrow == BatchActive, x[p+1:s,:], zero(T))
        fill!(accepted,false)
        step = one(T)
        for backtrack in 0:(safeguard ? max_backtracks : 0)
            @. θplus = clamp(θ + step*proposal,lo,hi)
            design!(D,θplus)
            project!(D,θplus,candidatefit,candidatecost)
            _batch_each!(_batch_accept!, y, state, fitted, cost, status, iterations,
                         accepted, delta, θplus, linear, candidatefit, candidatecost,
                         outcome, J, noise, y, priorσ, iteration, T(tol), safeguard,
                         T(cost_tolerance), backtrack == max_backtracks)
            all(accepted .| (status .!= BatchActive)) && break
            step *= T(step_reduction)
        end
        @. status = ifelse((status == BatchActive) & !accepted, BatchNoDescent, status)
        copyto!(θ,view(state,p+1:s,:))
    end
    @. status = ifelse(status == BatchActive, BatchIterationLimit, status)
    linearize!()
    covariance = fill!(similar(R),T(NaN))
    averaging_kernel = fill!(similar(R),T(NaN))
    _batch_each!(_batch_posterior!, y, status, outcome, R, scales, similar(R),
                 covariance, averaging_kernel, priorσ)
    invalid = (status .== BatchRankDeficient) .| (status .== BatchNoMeasurements) .|
              (status .== BatchInvalidModel)
    bad_columns = reshape(invalid,1,batch)
    @. state = ifelse(bad_columns,T(NaN),state)
    @. fitted = ifelse(bad_columns,T(NaN),fitted)
    @. cost = ifelse(invalid,T(Inf),cost)
    return (; state, fitted, covariance, averaging_kernel, cost, status, iterations)
end
