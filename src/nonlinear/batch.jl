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

"""
Criterion that ended a converged batch fit, per sounding. `StopStepTolerance`:
the projected gradient is stationary and the convergence measure of the
stopping rule is below `tol` (see [`ResolutionStopping`](@ref)), on a trial
whose cost is no larger than the reference cost. `StopCostResolution`: the
same, on a trial accepted only within the cost's floating-point resolution.
`StopShortenedTrial`: [`LegacyStopping`](@ref) certified the last shortened
trial without a cost decrease. `StopExactLinear`: no nonlinear state.
`StopStationaryWithoutDescent`: [`ResolutionStopping`](@ref) accepted no trial
that moved the state (every trial raised the cost by more than the allowance,
or rounded back onto the state), but the current state is stationary
(projected gradient at the bounds) and its Newton decrement is below `tol`;
the state is kept. `StopNone`: the fit did not converge.

The criteria form a closed `@enum`: a new stopping rule reuses these values.
They are solver diagnostics; all converged classes are equally converged.
"""
@enum BatchStopCriterion::UInt8 begin
    StopNone
    StopStepTolerance
    StopCostResolution
    StopShortenedTrial
    StopExactLinear
    StopStationaryWithoutDescent
end

"""
    BatchLineSearch

Trial-step rule of [`solve_batch`](@ref), carried by its type:
[`BacktrackingSearch`](@ref) or [`FullStepSearch`](@ref).
[`batch_line_search`](@ref) gives the rule of a scalar nonlinear strategy.

A new search is a new subtype with these methods; `solve_batch` needs no edit:
`_working_search(search, T)` (the search in the working precision),
`_max_backtracks(search)` (trials after the first), `_next_step(search, step, T)`
(the next trial's step length along the proposal, starting from one),
`_accept_trial(search, stopping, candidate, reference, T)` (acceptance and the
allowed increase over the reference cost), `_tolerance_allowance(search, cost, T)`
(the increase that labels a stop as cost resolution rather than step tolerance)
and `_searches_bounds(search)` (whether it checks the projected gradient at
active bounds). A search that defers to the stopping rule's allowance, as
[`BacktrackingSearch`](@ref) does, also defines `_cost_tolerance(search, T)`
(its relative cost tolerance).
"""
abstract type BatchLineSearch end

"""
    BacktrackingSearch(; step_reduction=0.5, max_backtracks=8, cost_tolerance=1e-6)

Safeguarded search. It tries the full Gauss–Newton step, then shortens it by
`step_reduction` up to `max_backtracks` times until the stopping rule accepts
the trial cost. `cost_tolerance` is the relative cost increase a trial may
have. At an active bound it checks the projected gradient and can search
along it if the restricted Gauss–Newton step fails.
"""
struct BacktrackingSearch{T<:AbstractFloat} <: BatchLineSearch
    step_reduction::T
    max_backtracks::Int
    cost_tolerance::T
    function BacktrackingSearch(step_reduction::T, max_backtracks::Integer, cost_tolerance::T) where {T<:AbstractFloat}
        0 < step_reduction < 1 || throw(ArgumentError("invalid backtrack step reduction"))
        max_backtracks >= 0 || throw(ArgumentError("invalid iteration limits"))
        isfinite(cost_tolerance) && cost_tolerance >= 0 || throw(ArgumentError("invalid cost tolerance"))
        return new{T}(step_reduction,Int(max_backtracks),cost_tolerance)
    end
end
BacktrackingSearch(step_reduction::Real, max_backtracks::Integer, cost_tolerance::Real) =
    BacktrackingSearch(promote(float(step_reduction),float(cost_tolerance))[1],max_backtracks,
                       promote(float(step_reduction),float(cost_tolerance))[2])
BacktrackingSearch(; step_reduction=0.5, max_backtracks=8, cost_tolerance=1e-6) =
    BacktrackingSearch(step_reduction,max_backtracks,cost_tolerance)

"""
    FullStepSearch()

Accept the first finite Gauss–Newton proposal of every iteration.
"""
struct FullStepSearch <: BatchLineSearch end

"""
    batch_line_search(strategy) -> BatchLineSearch

The batch trial-step rule of a scalar nonlinear strategy.
"""
batch_line_search(alg::SafeguardedGaussNewton) =
    BacktrackingSearch(alg.step_reduction,alg.max_backtracks,alg.cost_tolerance)
batch_line_search(::GaussNewton) = FullStepSearch()

# The search in the working precision, passed to the device kernels.
_working_search(s::BacktrackingSearch,::Type{T}) where T = BacktrackingSearch(T(s.step_reduction),s.max_backtracks,T(s.cost_tolerance))
_working_search(s::FullStepSearch,::Type{T}) where T = s
_max_backtracks(s::BacktrackingSearch) = s.max_backtracks
_max_backtracks(::FullStepSearch) = 0

"""
Multiple of `eps(T)`, relative to `max(1, cost)`, below which a change of the
MAP cost is not resolved in precision `T`: 1.5 × 10⁻⁵ in Float32 and
2.8 × 10⁻¹⁴ in Float64, below the default `cost_tolerance`. Summing the
`n + s` squared weighted residuals contributes only about √n·ε. The cost
noise of a fit is dominated by the rounding jitter of the forward model
itself: a relative model error ε_model at signal-to-noise ratio SNR moves the
cost by about 2·ε_model·SNR·√n, so at high SNR in Float32 this allowance can
be smaller than the cost noise, and trials then neither descend nor resolve.
[`ResolutionStopping`](@ref) does not rely on the cost for convergence: it
tests the Newton decrement.
"""
const COST_RESOLUTION_MULTIPLE = 128

"""
    BatchStopping

Acceptance and convergence rule of [`solve_batch`](@ref), carried by its type:
[`ResolutionStopping`](@ref) (the default) or [`LegacyStopping`](@ref).

A new rule is a new subtype with these methods; `solve_batch` needs no edit:
`_cost_allowance(stopping, search, cost, T)`, `_bound_acceptance(stopping,
candidate, reference, allowance, moved, at_bound, refined)`,
`_reference_cost(stopping, cost, best)`, `_keeps_best(stopping)`,
`_unaccepted_stationarity(stopping, trial, current)`,
`_convergence_measure(stopping, search, trial_d2, decrement)`,
`_unchanged_ends_search(stopping)` and `_stop_criterion(stopping, accepted,
candidate, reference, tolerance_allowance)`.
"""
abstract type BatchStopping end

"""
    ResolutionStopping(; resolution_multiple=COST_RESOLUTION_MULTIPLE)

A trial is accepted when its cost is at most
`best + τ·max(1, |best|)`, where `best` is the lowest accepted cost of the fit
so far and `τ = max(cost_tolerance, resolution_multiple·eps(T))`, also at
active bounds. Comparing with the best rather than the current cost bounds the
drift of trials accepted within the allowance to one allowance.

The fit converges when the projected gradient is stationary (first-order KKT
conditions at the bounds) and the Newton decrement of the iteration's joint
solve satisfies `d² ≤ tol·s`, with `s` the total number of states (linear and
nonlinear). The decrement is `d² = Σ_{j=p+1}^{s} (Qᵀr̃)_j²`, the nonlinear
block only, with `p` the number of linear states, `Q` the orthonormal factor
of the joint whitened Jacobian (linear columns `1:p` first) and `r̃` the
whitened residual and prior misfit: the squared length, in posterior units, of
the bound-projected variable-projection Gauss–Newton step for the nonlinear
state. The linear block `j = 1:p` is omitted because it vanishes at the
conditional coefficients up to the rounding of their solve, which no iteration
can change. This relies on an invariant of `solve_batch`: the linear states
are unbounded and re-solved conditionally at every trial, so the linear block
of the gradient is zero at every evaluated state. A bound on a linear state
would break the invariant; such a rule would need the full decrement.
In Float32 that rounding alone can exceed the threshold: in the
regression case of a fit at its optimum the full sum was 1.6 × 10⁻⁴ and the
nonlinear block 3.7 × 10⁻⁷, so the full sum would leave the fit uncertified. The decrement comes from one factorization; it does not difference
two solves, so its rounding floor is far below that of a step measured
between trial states. A trial accepted only within the allowance converges as
`StopCostResolution`. With a [`FullStepSearch`](@ref), which clamps rather than
projects its proposal at the bounds, the measure is the clamped full step.

When no trial moves the state, because every trial raised the cost by more
than the allowance or an accepted trial rounded back onto the state (each
nonlinear state within `UNCHANGED_STATE_ULPS` ulps, of `max(1, |θ|)` when the
trial did not lower the cost beyond its resolution), the search ends:
the current state converges as `StopStationaryWithoutDescent` if it is
stationary and its decrement is below the tolerance, and otherwise the fit
ends as `BatchNoDescent`. Fits that end as `BatchIterationLimit` or
`BatchNoDescent` return their lowest-cost state.
"""
struct ResolutionStopping <: BatchStopping
    resolution_multiple::Int
    function ResolutionStopping(resolution_multiple::Integer)
        resolution_multiple >= 0 || throw(ArgumentError("invalid cost resolution multiple"))
        return new(Int(resolution_multiple))
    end
end
ResolutionStopping(; resolution_multiple=COST_RESOLUTION_MULTIPLE) = ResolutionStopping(resolution_multiple)

"""
Number of ulps within which an accepted trial leaves a nonlinear state
unchanged. A trial step that small rounds back onto the state: it changes the
cost only by rounding, so [`ResolutionStopping`](@ref) ends the search instead
of accepting it. A trial that lowers the lowest cost by more than its
resolution is unchanged only within `UNCHANGED_STATE_ULPS` ulps of the state
itself. A trial that does not is also unchanged within that many ulps of the
state scale `max(1, |θ|)` (`_state_scale`, the scale of the differenced
Jacobian steps): a state near zero, such as a solar stretch offset `δ = s − 1`
or a small shift, enters the model at the absolute rounding of a unit-scale
quantity, so trials that move it by less change the model only by rounding.
"""
const UNCHANGED_STATE_ULPS = 4

# Magnitude against which a nonlinear state's rounding is measured: its own
# size, but at least one, so states near zero use the absolute unit rounding.
@inline _state_scale(x) = max(one(x),abs(x))

"""
    LegacyStopping()

The previous rule: `cost_tolerance` away from active bounds, a strict cost
decrease at an active bound whose projected gradient is not stationary, no
increase after refined probes, convergence on the accepted (possibly
shortened) trial, and on the last shortened trial without acceptance.
"""
struct LegacyStopping <: BatchStopping end

# Cost increase a trial may have.
@inline _cost_allowance(::LegacyStopping,search,cost,::Type{T}) where T = _cost_tolerance(search,T)*max(one(T),abs(cost))
@inline _cost_allowance(r::ResolutionStopping,search,cost,::Type{T}) where T =
    max(_cost_tolerance(search,T),T(r.resolution_multiple)*eps(T))*max(one(T),abs(cost))
# Cost a trial is compared with: the current cost (legacy) or the lowest
# accepted cost of the fit (resolution).
@inline _reference_cost(::LegacyStopping,cost,best) = cost
@inline _reference_cost(::ResolutionStopping,cost,best) = best
# Whether non-converged fits return their lowest-cost state.
@inline _keeps_best(::LegacyStopping) = false
@inline _keeps_best(::ResolutionStopping) = true
# Whether an accepted trial that rounds back onto the state ends the search.
@inline _unchanged_ends_search(::LegacyStopping) = false
@inline _unchanged_ends_search(::ResolutionStopping) = true
# Acceptance of a trial at an active bound (`at_bound`: the projected
# gradient is not stationary) or after refined probes.
@inline function _bound_acceptance(::LegacyStopping,candidate,cost,allowance,moved,at_bound,refined)
    accept = !refined || candidate <= cost
    return accept & (!at_bound || (moved && candidate < cost))
end
@inline _bound_acceptance(::ResolutionStopping,candidate,cost,allowance,moved,at_bound,refined) =
    !at_bound || (moved && candidate <= cost + allowance)
# An unaccepted final trial can certify convergence. Stationarity is tested on
# the trial (legacy) or on the current, unchanged state (resolution).
@inline _unaccepted_stationarity(::LegacyStopping,trial,current) = trial
@inline _unaccepted_stationarity(::ResolutionStopping,trial,current) = current
# Convergence measure: the trial's step (legacy) or the bound-projected Newton
# decrement of the iteration's joint solve (resolution). A full-step search
# does not project its proposal at the bounds but clamps it; its measure is
# the clamped full step it takes.
@inline _convergence_measure(::LegacyStopping,search,trial_d2,decrement) = trial_d2
@inline _convergence_measure(::ResolutionStopping,search,trial_d2,decrement) = decrement
@inline _convergence_measure(::ResolutionStopping,::FullStepSearch,trial_d2,decrement) = trial_d2
# Whether every nonlinear state of the trial is within `UNCHANGED_STATE_ULPS`
# ulps of itself or, for a trial that did not lower the cost beyond its
# resolution (`descended` false), of its scale `max(1, |θ|)`.
@inline function _unchanged_state(b,candidateθ,state,p,descended,::Type{T}) where T
    @inbounds for k in axes(candidateθ,1)
        current = state[p+k,b]
        scale = descended ? abs(current) : _state_scale(current)
        abs(candidateθ[k,b]-current) <= T(UNCHANGED_STATE_ULPS)*eps(T)*scale || return false
    end
    return true
end
# Keep the lowest-cost accepted state of a fit.
@inline function _record_best!(b,best,state,fitted,cost)
    @inbounds if cost[b] < best.cost[b]
        best.cost[b] = cost[b]
        for j in axes(state,1)
            best.state[j,b] = state[j,b]
        end
        for i in axes(fitted,1)
            best.fitted[i,b] = fitted[i,b]
        end
    end
    return nothing
end
@inline function _stop_criterion(::LegacyStopping,accepted,candidate,cost,tolerance_allowance)
    return accepted ? StopStepTolerance : StopShortenedTrial
end
@inline function _stop_criterion(::ResolutionStopping,accepted,candidate,cost,tolerance_allowance)
    accepted || return StopStationaryWithoutDescent
    return candidate <= cost + tolerance_allowance ? StopStepTolerance : StopCostResolution
end

function _batch_each!(f, reference::Matrix, args...)
    for b in axes(reference, 2)
        f(b, args...)
    end
    return nothing
end

# Conditional linear MAP followed by the modeled spectrum and its cost.
function _batch_projection!(y, factor, projection, trial)
    _batch_each!(_batch_factor!, y, factor...)
    _batch_each!(_batch_project!, y, projection...)
    return nothing
end

# Settled soundings already have their own fitted spectrum and accepted design.
function _batch_project_trial!(b, status, accepted, factor, projection)
    @inbounds if status[b] === BatchActive && !accepted[b]
        _batch_factor!(b, factor...)
        _batch_project!(b, projection...)
    end
    return nothing
end

function _batch_projection!(y, factor, projection, trial::NamedTuple{(:status, :accepted)})
    return _batch_each!(_batch_project_trial!, y, trial.status, trial.accepted, factor, projection)
end

@inline _usable(y, σ) = isfinite(y) && isfinite(σ) && σ > zero(σ)

@inline function _batch_probe_step(x, lower, upper, step, relstep, refined)
    natural_step = relstep * _state_scale(x)
    if refined
        step = max(step / oftype(step,16), min(step,natural_step))
    end
    # At a bound the difference is first order. A large caller-supplied
    # centered-difference step can give the wrong local KKT slope there.
    return x == lower || x == upper ? min(step,natural_step) : step
end

_batch_matching_backend(y, a) = false
_batch_matching_backend(::Matrix, ::Array) = true
_batch_matching_backend(y, a::Union{SubArray,Base.ReshapedArray}) = _batch_matching_backend(y,parent(a))

# Factor the equilibrated precision with diagonal pivoting. Keeping the
# columns in state order yields a possibly nontriangular square root.
@inline function _batch_correlation(P,i,j,b)
    @inbounds begin
        di,dj = sqrt(P[i,i,b]),sqrt(P[j,j,b])
        a,c = P[i,j,b],P[j,i,b]
    end
    if iszero(di) || iszero(dj)
        T = eltype(P)
        return iszero(a) && iszero(c) ? (zero(T),zero(T)) : (T(NaN),T(NaN))
    end
    large,small = max(di,dj),min(di,dj)
    return (a/large)/small,(c/large)/small
end

function _batch_prior_root!(b, U, P, remaining, valid)
    T = eltype(P)
    q = size(P,1)
    tolerance = 32eps(T)*max(1,q)
    @inbounds valid[b] = false
    @inbounds for j in 1:q
        d = P[j,j,b]
        isfinite(d) && d >= zero(T) || return
        remaining[j,b] = iszero(d) ? zero(T) : one(T)
    end
    @inbounds for j in 1:q
        for i in 1:j-1
            x,y = _batch_correlation(P,i,j,b)
            abs(x) <= one(T)+tolerance && abs(y) <= one(T)+tolerance &&
                abs(x-y) <= tolerance || return
        end
    end
    @inbounds for k in 1:q
        pivot = 0
        value = -T(Inf)
        for j in 1:q
            d = remaining[j,b]
            if d > value
                pivot,value = j,d
            end
        end
        if value <= tolerance
            # A PSD trailing block with all remaining diagonals near zero
            # must also have near-zero off-diagonals.
            for j in 1:q, i in 1:j-1
                isfinite(remaining[i,b]) && isfinite(remaining[j,b]) || continue
                x,y = _batch_correlation(P,i,j,b)
                residual = (x+y)/T(2)
                for row in 1:k-1
                    residual -= U[row,i,b]*U[row,j,b]
                end
                abs(residual) <= tolerance || return
            end
            break
        end
        diagonal = sqrt(value)
        U[k,pivot,b] = diagonal
        remaining[pivot,b] = -T(Inf)
        for j in 1:q
            isfinite(remaining[j,b]) || continue
            x,y = _batch_correlation(P,pivot,j,b)
            residual = (x+y)/T(2)
            for row in 1:k-1
                residual -= U[row,pivot,b]*U[row,j,b]
            end
            factor = residual/diagonal
            U[k,j,b] = factor
            remaining[j,b] -= abs2(factor)
            remaining[j,b] >= -tolerance || return
        end
    end
    @inbounds for j in 1:q, i in 1:q
        U[i,j,b] *= sqrt(P[j,j,b])
    end
    @inbounds valid[b] = true
    return
end

function _check_batch_prior_matrix(y::AbstractMatrix{T}, matrix, q, name) where T
    matrix isa AbstractArray{T,3} && _batch_matching_backend(y,matrix) ||
        throw(ArgumentError("$name must match the measurement backend and element type"))
    size(matrix) == (q,q,size(y,2)) || throw(DimensionMismatch("$name must be q × q × batch"))
    return nothing
end

_batch_prior_root(y::AbstractMatrix, precision::Nothing, q) = nothing
function _batch_prior_root(y::AbstractMatrix{T}, precision, q) where T
    _check_batch_prior_matrix(y,precision,q,"nonlinear precision")
    root = fill!(similar(y,T,size(precision)),zero(T))
    remaining = similar(y,T,(q,size(y,2)))
    valid = similar(y,Bool,(size(y,2),))
    _batch_each!(_batch_prior_root!,y,root,precision,remaining,valid)
    all(valid) || throw(ArgumentError("nonlinear precision must be finite, symmetric and positive semidefinite"))
    return root
end

@inline _diagonal_priors(priorσ, ::Nothing) = size(priorσ,1)
@inline _diagonal_priors(priorσ, U) = size(priorσ,1) - size(U,1)

@inline _prior_delta(b, j, value, ::Nothing) = value
@inline _prior_delta(b, j, value, prior) = value - @inbounds(prior[j,b])

@inline _batch_prior_norm(b, U::Nothing, x, offset, prior, prior_offset) = zero(eltype(x))
@inline function _batch_prior_norm(b, U, x, offset, prior, prior_offset)
    total = zero(eltype(U))
    q = size(U,1)
    @inbounds for i in 1:q
        z = zero(total)
        for j in 1:q
            z += U[i,j,b] * _prior_delta(b,prior_offset+j,x[offset+j,b],prior)
        end
        total += abs2(z)
    end
    return total
end

# Scaled, twice-orthogonalized modified Gram-Schmidt on the augmented
# measurement/prior matrix. Squaring its condition number loses weak states.
@inline function _batch_qr!(b, Q, R, scales, rhs, x, rows, cols, ranktol, fixed=nothing, measure=nothing)
    T = eltype(Q)
    @inbounds for j in 1:cols
        if fixed !== nothing && fixed[j,b]
            scales[j,b] = one(T)
            for i in 1:rows
                Q[i,j,b] = zero(T)
            end
            for k in 1:j-1
                R[k,j,b] = zero(T)
            end
            R[j,j,b] = one(T)
            x[j,b] = zero(T)
            continue
        end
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
    # Newton decrement: squared components of `Qᵀr̃` of the joint solve over the
    # measured columns, before back-substitution.
    if measure !== nothing
        total = zero(T)
        @inbounds for j in measure.first:cols
            total += abs2(x[j,b])
        end
        @inbounds measure.values[b] = total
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

# The right-hand side is the negative residual of the augmented MAP system.
# Its product with a Jacobian column points downhill. At a bound, fix a
# coordinate with an outward downhill direction and solve on the free set.
# Keep a scaled projected gradient for variables the QR direction might stall.
function _batch_bound_direction!(b, Q, rhs, state, bounds, rows, cols)
    T = eltype(Q)
    q = size(bounds.lo, 1)
    p = cols - q
    @inbounds begin
        bounds.active[b] = false
        bounds.stationary[b] = true
        for k in 1:q
            current = state[p+k,b]
            bounds.active[b] |= current == bounds.lo[k,b] || current == bounds.hi[k,b]
        end
        bounds.active[b] || return nothing
        for j in 1:p
            bounds.fixed[j,b] = false
        end
        distance = zero(T)
        for k in 1:q
            j = p + k
            scale = zero(T)
            for i in 1:rows
                scale = max(scale, abs(Q[i,j,b]))
            end
            bounds.fixed[j,b] = false
            bounds.gradient_step[k,b] = zero(T)
            # Leave deficient columns to the usual QR/status checks.
            isfinite(scale) && scale > 0 || continue
            slope, norm2 = zero(T), zero(T)
            for i in 1:rows
                value = Q[i,j,b] / scale
                slope += value * rhs[i,b]
                norm2 += abs2(value)
            end
            lower = bounds.lo[k,b] - state[j,b]
            upper = bounds.hi[k,b] - state[j,b]
            bounds.fixed[j,b] = (iszero(lower) && slope <= 0) || (iszero(upper) && slope >= 0)
            step = clamp((slope / norm2) / scale, lower, upper)
            bounds.gradient_step[k,b] = step
            distance += abs2(step * scale) * norm2
        end
        bounds.stationary[b] = distance <= bounds.tol * cols
        return bounds.fixed
    end
end

# Solve exact conditional coefficients or a joint local increment in
# linear-then-nonlinear coordinates.
function _batch_factor!(b, J, y, σ, prior, priorσ, state, fitted,
                        Q, R, scales, rhs, x, outcome, joint, affine_offset, ranktol, prior_root,
                        bounds=nothing, measure=nothing)
    T = eltype(J)
    n, cols = size(J,1), size(J,2) - Int(affine_offset)
    count = 0
    @inbounds for i in 1:n
        good = _usable(y[i,b], σ[i,b])
        count += good
        if good && joint
            rhs[i,b] = (y[i,b] - fitted[i,b]) / σ[i,b]
        elseif good && affine_offset
            offset = J[i,cols+1,b]
            if !isfinite(offset)
                outcome[b] = BatchInvalidModel
                return
            end
            rhs[i,b] = (y[i,b] - offset) / σ[i,b]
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
    diagonal = min(cols,_diagonal_priors(priorσ,prior_root))
    @inbounds for j in 1:diagonal
        precision_root = inv(priorσ[j,b])
        rhs[n+j,b] = (joint ? prior[j,b]-state[j,b] : prior[j,b]) * precision_root
        for k in 1:cols
            Q[n+j,k,b] = j == k ? precision_root : zero(T)
        end
    end
    if prior_root !== nothing
        @inbounds for i in diagonal+1:cols
            value = zero(T)
            for j in 1:diagonal
                Q[n+i,j,b] = zero(T)
            end
            for j in diagonal+1:cols
                weight = prior_root[i-diagonal,j-diagonal,b]
                Q[n+i,j,b] = weight
                value += weight * (prior[j,b]-state[j,b])
            end
            rhs[n+i,b] = value
        end
    end
    fixed = bounds === nothing ? nothing : _batch_bound_direction!(b,Q,rhs,state,bounds,n+cols,cols)
    @inbounds outcome[b] = _batch_qr!(b, Q, R, scales, rhs, x, n+cols, cols, ranktol, fixed, measure)
    return
end

function _batch_project!(b, D, y, σ, prior, priorσ, theta, linear, outcome, fitted, cost,
                         affine_offset, prior_root)
    T = eltype(D)
    @inbounds if outcome[b] != BatchActive
        cost[b] = T(Inf)
        return
    end
    p = size(linear,1)
    total = zero(T)
    @inbounds for i in axes(D,1)
        value = affine_offset ? D[i,p+1,b] : zero(T)
        for j in 1:p
            value += D[i,j,b] * linear[j,b]
        end
        fitted[i,b] = value
        if _usable(y[i,b], σ[i,b])
            total += abs2((value-y[i,b]) / σ[i,b])
        end
    end
    @inbounds for j in 1:_diagonal_priors(priorσ,prior_root)
        v = j <= p ? linear[j,b] : theta[j-p,b]
        total += abs2((v-prior[j,b]) / priorσ[j,b])
    end
    total += _batch_prior_norm(b,prior_root,theta,0,prior,p)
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

function _batch_affine_difference!(b, J, D, plus, minus, θ, θplus, θminus, linear,
                                  y, σ, k)
    T = eltype(J)
    p = size(linear,1)
    @inbounds begin
        forward_step = θplus[k,b] - θ[k,b]
        backward_step = θ[k,b] - θminus[k,b]
        for i in axes(D,1)
            derivative = zero(T)
            if _usable(y[i,b], σ[i,b])
                forward = plus[i,p+1,b] - D[i,p+1,b]
                backward = D[i,p+1,b] - minus[i,p+1,b]
                for j in 1:p
                    forward += (plus[i,j,b] - D[i,j,b]) * linear[j,b]
                    backward += (D[i,j,b] - minus[i,j,b]) * linear[j,b]
                end
                if isfinite(forward) && isfinite(backward)
                    derivative = (forward + backward) / (θplus[k,b] - θminus[k,b])
                elseif isfinite(forward) && forward_step > zero(T)
                    derivative = forward / forward_step
                elseif isfinite(backward) && backward_step > zero(T)
                    derivative = backward / backward_step
                else
                    derivative = T(NaN)
                end
            end
            J[i,p+k,b] = derivative
        end
    end
    return
end

function _batch_accept!(b, state, fitted, cost, D, status, iterations, accepted, delta,
                        candidateθ, linear, candidatefit, candidatecost, candidateD, outcome,
                        J, σ, y, priorσ, iteration, tol, search, stopping, last_trial,
                        prior_root, bounds, decrement, best, criterion)
    T = eltype(state)
    @inbounds if status[b] != BatchActive || accepted[b]
        return
    end
    @inbounds outcome[b] != BatchActive && return
    @inbounds reference = _reference_cost(stopping,cost[b],best.cost[b])
    @inbounds accepted_cost, allowance = _accept_trial(search, stopping, candidatecost[b], reference, T)
    p = size(linear,1)
    stationary = true
    current_stationary = true
    if bounds !== nothing
        @inbounds begin
            stationary = bounds.stationary[b]
            current_stationary = stationary
            moved = false
            for k in axes(candidateθ,1)
                value = candidateθ[k,b]
                if value != state[p+k,b]
                    moved = true
                    # Recompute the one-sided gradient before declaring a new
                    # active constraint stationary.
                    stationary &= value != bounds.lo[k,b] && value != bounds.hi[k,b]
                end
            end
            accepted_cost &= _bound_acceptance(stopping,candidatecost[b],reference,allowance,moved,
                                               bounds.active[b] && !bounds.stationary[b],bounds.refined[b])
        end
    end
    # An accepted trial that rounds back onto the state is no step. It ends the
    # search unless a projected-gradient search at an active bound is pending.
    final_trial = last_trial
    @inbounds descended = candidatecost[b] < reference - allowance
    if accepted_cost && _unchanged_ends_search(stopping) && _unchanged_state(b,candidateθ,state,p,descended,T)
        accepted_cost = false
        @inbounds pending = bounds !== nothing && bounds.active[b] && !bounds.stationary[b]
        final_trial = last_trial || !pending
    end
    !accepted_cost && !final_trial && return
    diagonal = _diagonal_priors(priorσ,prior_root)
    d2 = zero(T)
    @inbounds for j in axes(state,1)
        v = j <= p ? linear[j,b] : candidateθ[j-p,b]
        delta[j,b] = v - state[j,b]
        j <= diagonal && (d2 += abs2(delta[j,b] / priorσ[j,b]))
        accepted_cost && (state[j,b] = v)
    end
    d2 += _batch_prior_norm(b,prior_root,delta,p,nothing,0)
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
    if accepted_cost
        @inbounds for j in axes(D,2), i in axes(D,1)
            D[i,j,b] = candidateD[i,j,b]
        end
    end
    @inbounds begin
        tolerance_allowance = _tolerance_allowance(search,reference,T)
        stop = _stop_criterion(stopping,accepted_cost,candidatecost[b],reference,tolerance_allowance)
        accepted_cost && (cost[b] = candidatecost[b])
        _keeps_best(stopping) && accepted_cost && _record_best!(b,best,state,fitted,cost)
        iterations[b] = iteration
        accepted[b] = accepted_cost
        tested = accepted_cost ? stationary : _unaccepted_stationarity(stopping,stationary,current_stationary)
        if tested && _convergence_measure(stopping,search,d2,decrement[b]) <= tol * size(state,1)
            status[b] = BatchConverged
            criterion[b] = stop
        elseif final_trial && !last_trial
            # The search ended on a trial that did not move the state.
            status[b] = BatchNoDescent
        end
    end
    return
end
# Whether the search accepts a trial cost, and the allowed increase over the reference cost.
@inline _accept_trial(::FullStepSearch,stopping,candidate,reference,::Type{T}) where T = (true, T(Inf))
@inline function _accept_trial(search::BacktrackingSearch,stopping,candidate,reference,::Type{T}) where T
    allowance = _cost_allowance(stopping,search,reference,T)
    return candidate <= reference + allowance, allowance
end
# The search's own relative cost tolerance.
@inline _cost_tolerance(search::BacktrackingSearch,::Type{T}) where T = search.cost_tolerance
@inline _tolerance_allowance(search::BacktrackingSearch,cost,::Type{T}) where T = _cost_tolerance(search,T)*max(one(T),abs(cost))
@inline _tolerance_allowance(::FullStepSearch,cost,::Type{T}) where T = T(Inf)

function _batch_posterior!(b, status, outcome, R, scales, invR, cov, ak, priorσ, prior_root,
                           Q, J, y, noise)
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
    # Undoing column scaling in opposite orders can differ by roundoff.
    # Compute each covariance entry once and mirror it exactly.
    @inbounds for j in 1:s, i in 1:j
        v = zero(T)
        for k in j:s
            v += invR[i,k,b] * invR[j,k,b]
        end
        posterior = (v / scales[i,b]) / scales[j,b]
        cov[i,j,b] = posterior
        cov[j,i,b] = posterior
        if prior_root === nothing
            ak[i,j,b] = T(i==j) - (posterior / priorσ[j,b]) / priorσ[j,b]
            ak[j,i,b] = T(i==j) - (posterior / priorσ[i,b]) / priorσ[i,b]
        end
    end
    if prior_root !== nothing
        # Each column is the augmented least-squares response to a unit
        # perturbation in a true state coordinate. The data rows alone
        # are perturbed, avoiding cancellation in I − cov * prior precision.
        @inbounds for j in 1:s, i in 1:s
            value = zero(T)
            for r in axes(J,1)
                if _usable(y[r,b],noise[r,b])
                    value += Q[r,i,b] * (J[r,j,b]/noise[r,b])
                end
            end
            ak[i,j,b] = value
        end
        @inbounds for j in 1:s
            for i in s:-1:1
                value = ak[i,j,b]
                for k in i+1:s
                    value -= R[i,k,b] * ak[k,j,b]
                end
                ak[i,j,b] = value/R[i,i,b]
            end
            for i in 1:s
                ak[i,j,b] /= scales[i,b]
            end
        end
    end
    return
end

"""
    OptimalEstimationRetrievals.batch_trial_design!(design!, D, θ, trial)

Evaluate the design for a line-search trial. The default calls `design!(D, θ)`.
Specialize on the callback type to evaluate only soundings with
`trial.status[b] == BatchActive && !trial.accepted[b]`. Both flags are read-only
arrays on the measurement backend. Inactive or already accepted columns of
`D` may retain stale values. The initial design, finite differences and
posterior still use the full design or analytic Jacobian callback.
"""
batch_trial_design!(design!,D,θ,trial) = design!(D,θ)

"""
    solve_batch(design!, y, noise, linear_prior, linear_sigma, nonlinear_prior,
                nonlinear_sigma; initial=nonlinear_prior, max_iter=12,
                tol=1e-5, relstep=cbrt(eps(eltype(y))),
                ranktol=32eps(eltype(y)), lower=nothing, upper=nothing, steps=nothing,
                line_search=BacktrackingSearch(), stopping=ResolutionStopping(), affine_offset=false,
                nonlinear_precision=nothing, nonlinear_prior_root=nothing,
                nonlinear_jacobian=nothing)

Fit independent separable models `y ≈ design(θ)*c` with diagonal Gaussian
noise and Gaussian priors. Each matrix has one column per sounding. The model callback
fills `D[channel,coefficient,sounding]` via `design!(D, θ)`. It must accept
arbitrary batch sizes, evaluate the whole batch on the selected backend, and
support finite differences in the nonlinear coordinates. To skip completed
soundings during line search, specialize `OptimalEstimationRetrievals.batch_trial_design!`.
Optional nonlinear lower and upper bounds are state-by-sounding matrices.
Differences are clipped to these bounds, becoming one-sided at endpoints.
Supply absolute finite-difference steps as a vector or state-by-sounding
matrix with `steps`.
`line_search` is a [`BacktrackingSearch`](@ref), which backtracks uphill
steps, or a [`FullStepSearch`](@ref), which accepts the first finite proposal;
`stopping` is a [`ResolutionStopping`](@ref) (the default) or a
[`LegacyStopping`](@ref). At an active bound the safeguarded solve checks
the projected gradient using a one-sided probe capped by the relative
step scale and can search along it if the restricted
Gauss–Newton step fails. A stalled sounding at a bound may relinearize
once with caller-supplied probes shortened up to sixteenfold, within
`max_iter`; [`LegacyStopping`](@ref) then requires non-increasing costs.
Local covariance at a bound is unconstrained.

`nonlinear_jacobian(D, G, θ, c)` optionally supplies analytic derivatives
instead of finite differences. It must fill `D` exactly as `design!(D, θ)`
does and, in the same call, `G[channel,k,sounding]` with the partial
derivative of the model `D[:,1:p,b]*c[:,b]` (plus the offset column with
`affine_offset=true`) with respect to `θ[k,b]` at fixed coefficients `c`.
`c` is a read-only `p × batch` array, possibly a view, holding the current
linear coefficients. `G` is an `n × q × batch` array of the measurement type
and backend, a strided view of the solver's joint Jacobian holding the
previous linearization; write every entry, with indexing, views or
broadcasting. This is the quantity the finite differences approximate: the
joint Gauss–Newton Jacobian `[D ∂(Dc)/∂θ]` in linear-then-nonlinear
coordinates. Because `c` is the conditional optimum at `θ`, eliminating the
coefficients from that joint step gives Kaufman's variable-projection step
for `θ`, not the full Golub–Pereyra Jacobian. The solver evaluates the
callback only at accepted, feasible states, so it never probes beyond the
bounds. Rows at masked observations are ignored and may hold any value. A
nonfinite derivative at an included observation fails the sounding as an
invalid model. Supply `nonlinear_jacobian` or `steps`, not both. Without
`nonlinear_jacobian` the solver differences `design!` as described above.

With `affine_offset=true`, `D` has `p+1` columns for `p` linear coefficients.
The final column supplies an additive model offset that may vary over
channels, soundings and nonlinear states. It is included in `fitted` and
in the nonlinear Jacobian with a fixed multiplier of one. The other `p`
columns and both sets of priors retain their usual interpretation. A finite
side of a nonlinear difference is used if the other side leaves the model
domain at an included observation. Safeguarded fitting backtracks a proposal
with nonfinite model values at included observations.

An infinite prior standard deviation leaves that coordinate free. Nonfinite
measurements and nonpositive/nonfinite noise are masked. Nonfinite model
values on included observations and deficient augmented Jacobians fail the
affected sounding. `ranktol` applies after column equilibration.

`nonlinear_precision` may supply the full nonlinear prior precision as a
state × state × sounding array on the measurement backend. Each matrix
must be finite, symmetric and positive semidefinite in the supplied state
coordinates. It replaces the weights from `nonlinear_sigma`, which still
requires positive entries. Directions at numerical zero after diagonal
equilibration carry no prior penalty.

`nonlinear_prior_root` instead supplies a finite factor `U` of identical
shape and backend. The prior penalty is `norm(U * (θ - θ_prior))^2` for each
sounding. If the prior covariance is `L * L'`, pass `inv(L)` to preserve weak
directions that could be lost when rounding the precision matrix before
factoring it. Supply at most one of these two keywords.

Outputs remain on the input backend. `state` stacks linear and nonlinear
states. `criterion` records the [`BatchStopCriterion`](@ref) that ended each
converged fit; it is a solver diagnostic, and all converged criteria are
equally converged. `decrement` is the Newton decrement `d²` (see
[`ResolutionStopping`](@ref)) at the returned state: the squared length of the
remaining bound-projected nonlinear Gauss–Newton step in posterior units, so
`√d²` is that step in posterior standard deviations; zero without nonlinear
states and NaN for failed fits. `covariance` and `averaging_kernel` contain
all cross terms in these coordinates. The cost includes measurement and prior
terms. Inspect `status` for each sounding. Supported arrays are Matrix and CUDA.CuMatrix.
"""
function solve_batch(design!, y::AbstractMatrix{T}, noise::AbstractMatrix{T},
                     linear_prior::AbstractMatrix{T}, linear_sigma::AbstractMatrix{T},
                     nonlinear_prior::AbstractMatrix{T}, nonlinear_sigma::AbstractMatrix{T};
                     initial=nonlinear_prior, max_iter::Int=12, tol=1e-5,
                     relstep=cbrt(eps(T)), ranktol=32eps(T),
                     lower=nothing, upper=nothing, steps=nothing,
                     line_search::BatchLineSearch=BacktrackingSearch(), stopping::BatchStopping=ResolutionStopping(),
                     affine_offset::Bool=false, nonlinear_precision=nothing, nonlinear_prior_root=nothing,
                     nonlinear_jacobian=nothing) where {T<:AbstractFloat}
    n, batch = size(y)
    size(noise) == size(y) || throw(DimensionMismatch("noise and measurement sizes differ"))
    p, q = size(linear_prior,1), size(nonlinear_prior,1)
    s = p + q
    n > 0 && batch > 0 && p > 0 || throw(ArgumentError("empty batch, spectrum, or linear state"))
    size(linear_prior) == size(linear_sigma) == (p,batch) || throw(DimensionMismatch("linear prior size"))
    size(nonlinear_prior) == size(nonlinear_sigma) == size(initial) == (q,batch) ||
        throw(DimensionMismatch("nonlinear prior/initial sizes differ"))
    max_iter > 0 || throw(ArgumentError("invalid iteration limits"))
    all(v -> isfinite(v) && v > 0, (tol,relstep,ranktol)) || throw(ArgumentError("invalid tolerances"))
    prior = vcat(linear_prior, nonlinear_prior)
    priorσ = vcat(linear_sigma, nonlinear_sigma)
    all(isfinite, prior) && all(isfinite, initial) && all(>(zero(T)), priorσ) ||
        throw(ArgumentError("priors/initial states must be finite and prior standard deviations positive"))
    prior_root = if isnothing(nonlinear_prior_root)
        _batch_prior_root(y,nonlinear_precision,q)
    else
        isnothing(nonlinear_precision) ||
            throw(ArgumentError("supply nonlinear_precision or nonlinear_prior_root, not both"))
        _check_batch_prior_matrix(y,nonlinear_prior_root,q,"nonlinear prior root")
        all(isfinite,nonlinear_prior_root) || throw(ArgumentError("nonlinear prior root must be finite"))
        nonlinear_prior_root
    end

    search = _working_search(line_search,T)
    function bounds(input, fallback)
        result = similar(y, T, (q,batch))
        isnothing(input) && return fill!(result, fallback)
        size(input) == (q,batch) || throw(DimensionMismatch("nonlinear bound size"))
        return copyto!(result, input)
    end
    lo, hi = bounds(lower,T(-Inf)), bounds(upper,T(Inf))
    all(lo .< hi) && all(lo .<= initial) && all(initial .<= hi) ||
        throw(ArgumentError("bounds must be ordered and enclose the initial state"))
    analytic = nonlinear_jacobian !== nothing
    analytic && steps !== nothing &&
        throw(ArgumentError("supply nonlinear_jacobian or finite difference steps, not both"))
    # Finite-difference workspaces are empty on the analytic path, which
    # keeps their types (and the solver's inference) unchanged.
    difference_batch = analytic ? 0 : batch
    h = similar(y, T, (q,difference_batch))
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
    # Broadcast constants in the working precision.
    nan, inf, relative_step = T(NaN), T(Inf), T(relstep)

    alloc(dims...) = similar(y,T,dims)
    D = alloc(n,p+Int(affine_offset),batch)
    # `Dplus` and `θplus` also hold the trial states of every line search.
    Dplus, Dminus = similar(D), alloc(n,p+Int(affine_offset),difference_batch)
    J = alloc(n,s,batch)
    # The analytic callback writes its derivatives straight into the
    # nonlinear columns of the joint Jacobian.
    G = view(J,:,p+1:s,:)
    Q = alloc(n+s,s,batch)
    R = alloc(s,s,batch)
    scales, rhs = alloc(s,batch), alloc(n+s,batch)
    x = alloc(s,batch)
    linear = view(x,1:p,:)
    state = alloc(s,batch)
    fill!(state,T(NaN))
    θ = copy(initial)
    θplus, θminus = similar(θ), similar(θ,T,(q,difference_batch))
    fitted, candidatefit = similar(y), similar(y)
    fill!(fitted,T(NaN))
    cost, candidatecost = alloc(batch), alloc(batch)
    status = similar(y,BatchFitStatus,(batch,))
    outcome = similar(status)
    iterations = fill!(similar(y,Int32,(batch,)),0)
    accepted = similar(y,Bool,(batch,))
    proposal, delta = alloc(q,batch), similar(state)
    criterion = fill!(similar(y,BatchStopCriterion,(batch,)),StopNone)
    # Newton decrement of the current joint linearization, per sounding.
    decrement = fill!(alloc(batch),T(NaN))
    # The linear block of `Qᵀr̃` vanishes at the conditional coefficients up to
    # their rounding, which no iteration changes; the decrement measures the
    # nonlinear block, Kaufman's variable-projection step.
    measure = (; values=decrement, first=p+1)
    # Lowest cost so far and its state; the resolution rule accepts against it.
    best = (; cost=alloc(batch), state=similar(state), fitted=similar(fitted))
    bound_state = if _searches_bounds(search) && q > 0 && (lower !== nothing || upper !== nothing)
        (; lo, hi, gradient_step=similar(proposal), tol=T(tol),
           fixed=similar(y,Bool,(s,batch)), active=fill!(similar(accepted),false),
           stationary=fill!(similar(accepted),true), refined=fill!(similar(accepted),false))
    end
    function project!(design, θtrial, prediction, objective, trial)
        factor = (design, y, noise, prior, priorσ, state, fitted, Q, R, scales, rhs,
                  x, outcome, false, affine_offset, T(ranktol), nothing)
        projection = (design, y, noise, prior, priorσ, θtrial, linear, outcome,
                      prediction, objective, affine_offset, prior_root)
        _batch_projection!(y, factor, projection, trial)
    end
    function differences!(bounds)
        if steps === nothing
            @. h = relative_step*_state_scale(θ)
        end
        for k in 1:q
            copyto!(θplus,θ)
            copyto!(θminus,θ)
            if steps !== nothing && bound_state !== nothing
                relative = relative_step
                @views @. θplus[k,:] = min(hi[k,:], θ[k,:] + _batch_probe_step(θ[k,:],lo[k,:],hi[k,:],h[k,:],relative,bound_state.refined))
                @views @. θminus[k,:] = max(lo[k,:], θ[k,:] - _batch_probe_step(θ[k,:],lo[k,:],hi[k,:],h[k,:],relative,bound_state.refined))
            else
                @views @. θplus[k,:] = min(hi[k,:], θ[k,:] + h[k,:])
                @views @. θminus[k,:] = max(lo[k,:], θ[k,:] - h[k,:])
            end
            design!(Dplus,θplus)
            design!(Dminus,θminus)
            if affine_offset
                _batch_each!(_batch_affine_difference!, y, J, D, Dplus, Dminus, θ, θplus,
                             θminus, view(state,1:p,:), y, noise, k)
            else
                _batch_each!(_batch_difference!, y, J, Dplus, Dminus, θplus, θminus,
                             view(state,1:p,:), k)
            end
        end
    end
    function jacobian!(bounds)
        if analytic
            # The base design and its derivatives come from one model pass.
            nonlinear_jacobian(D,G,θ,view(state,1:p,:))
        end
        copyto!(view(J,:,1:p,:), affine_offset ? view(D,:,1:p,:) : D)
        analytic || differences!(bounds)
    end
    factor!(bounds, measure) =
        _batch_each!(_batch_factor!, y, J, y, noise, prior, priorσ, state, fitted,
                     Q, R, scales, rhs, x, outcome, true, false, T(ranktol), prior_root, bounds, measure)
    function linearize!(bounds=nothing, measure=nothing)
        jacobian!(bounds)
        factor!(bounds, measure)
    end
    function backtrack!(iteration)
        step = one(T)
        for backtrack in 0:_max_backtracks(search)
            @. θplus = clamp(θ + step*proposal,lo,hi)
            # The probe workspace holds trials after the Jacobian is assembled.
            # Each accepted sounding updates its own base design for the next pass.
            trial = (; status, accepted)
            batch_trial_design!(design!,Dplus,θplus,trial)
            project!(Dplus,θplus,candidatefit,candidatecost,trial)
            _batch_each!(_batch_accept!, y, state, fitted, cost, D, status, iterations,
                         accepted, delta, θplus, linear, candidatefit, candidatecost, Dplus,
                         outcome, J, noise, y, priorσ, iteration, T(tol), search, stopping,
                         backtrack == _max_backtracks(search), prior_root, bound_state,
                         decrement, best, criterion)
            all(accepted .| (status .!= BatchActive)) && return true
            step = _next_step(search,step,T)
        end
        return false
    end
    function search!(iteration)
        backtrack!(iteration) && return true
        bound_state === nothing && return false
        retry = (status .== BatchActive) .& .!accepted .& bound_state.active .& .!bound_state.stationary
        any(retry) || return false
        # Ignore completed soundings and try feasible first-order descent at
        # the remaining active bounds.
        retry_row = reshape(retry,1,batch)
        @. proposal = ifelse(retry_row,bound_state.gradient_step,proposal)
        return backtrack!(iteration)
    end
    design!(D,θ)
    project!(D, θ, fitted, cost, nothing)
    copyto!(status,outcome)
    statusrow = reshape(status,1,batch)
    @views @. state[1:p,:] = ifelse(statusrow == BatchActive, linear, nan)
    copyto!(view(state,p+1:s,:),θ)
    if q == 0
        @. criterion = ifelse(status == BatchActive, StopExactLinear, criterion)
        @. status = ifelse(status == BatchActive, BatchConverged, status)
    end
    copyto!(best.cost,cost)
    copyto!(best.state,state)
    copyto!(best.fitted,fitted)
    for iteration in 1:max_iter
        any(==(BatchActive),status) || break
        @. iterations = ifelse(status == BatchActive, Int32(iteration), iterations)
        linearize!(bound_state, measure)
        @. status = ifelse(status == BatchActive, outcome, status)
        @views @. proposal = ifelse(statusrow == BatchActive, x[p+1:s,:], zero(T))
        fill!(accepted,false)
        complete = search!(iteration)
        # Only caller-supplied difference probes can be shortened.
        if !complete && bound_state !== nothing && steps !== nothing
            retry = (status .== BatchActive) .& .!accepted .& bound_state.active .& .!bound_state.refined
            if any(retry)
                # The first linearization can span appreciable curvature.
                # Retry at the same accepted state with shorter probes and
                # keep them for subsequent iterations of this sounding.
                @. bound_state.refined = bound_state.refined | retry
                @. status = ifelse((status == BatchActive) & !accepted & !retry, BatchNoDescent, status)
                copyto!(θ,view(state,p+1:s,:))
                linearize!(bound_state, measure)
                failed = retry .& (outcome .!= BatchActive)
                @. bound_state.refined = bound_state.refined & !failed
                @. status = ifelse(failed, BatchNoDescent, status)
                retry_row = reshape(retry,1,batch)
                @views @. proposal = ifelse(retry_row & (statusrow == BatchActive),x[p+1:s,:],zero(T))
                search!(iteration)
            end
        end
        @. status = ifelse((status == BatchActive) & !accepted, BatchNoDescent, status)
        copyto!(θ,view(state,p+1:s,:))
    end
    @. status = ifelse(status == BatchActive, BatchIterationLimit, status)
    if _keeps_best(stopping)
        # Fits that end without certification return their lowest-cost state.
        restore = (status .== BatchIterationLimit) .| (status .== BatchNoDescent)
        if any(restore)
            restore_row = reshape(restore,1,batch)
            @. state = ifelse(restore_row,best.state,state)
            @. fitted = ifelse(restore_row,best.fitted,fitted)
            @. cost = ifelse(restore,best.cost,cost)
            copyto!(θ,view(state,p+1:s,:))
            # The finite-difference Jacobian is taken about the base design.
            analytic || design!(D,θ)
        end
    end
    jacobian!(nothing)
    # The reported decrement is the bound-projected one at the returned state;
    # the posterior then uses the full joint factorization.
    bound_state === nothing || factor!(bound_state, measure)
    factor!(nothing, bound_state === nothing ? measure : nothing)
    covariance = fill!(similar(R),T(NaN))
    averaging_kernel = fill!(similar(R),T(NaN))
    _batch_each!(_batch_posterior!, y, status, outcome, R, scales, similar(R),
                 covariance, averaging_kernel, priorσ, prior_root, Q, J, y, noise)
    invalid = (status .== BatchRankDeficient) .| (status .== BatchNoMeasurements) .|
              (status .== BatchInvalidModel)
    bad_columns = reshape(invalid,1,batch)
    @. state = ifelse(bad_columns,nan,state)
    @. fitted = ifelse(bad_columns,nan,fitted)
    @. cost = ifelse(invalid,inf,cost)
    @. decrement = ifelse(invalid | (outcome != BatchActive),nan,decrement)
    return (; state, fitted, covariance, averaging_kernel, cost, status, iterations, criterion, decrement)
end
# Step length of the next trial along the proposal. A full-step search has
# one trial, so its rule is never applied.
_next_step(s::BacktrackingSearch,step,::Type{T}) where T = step*s.step_reduction
_next_step(::FullStepSearch,step,::Type{T}) where T = step
# Only the safeguarded search checks the projected gradient at active bounds.
_searches_bounds(::BacktrackingSearch) = true
_searches_bounds(::FullStepSearch) = false
