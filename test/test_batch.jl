using Test, OptimalEstimationRetrievals, LinearAlgebra

# Exercise the same callback, masks and status checks on host and device.
function check_batch(to_backend, ::Type{T}=Float64) where T
    axis = reshape(T.(range(-1.0,1.0,length=31)),:,1)
    batch = 4
    coord = to_backend(axis)
    function design!(D, θ)
        @views D[:,1,:] .= 1
        @views D[:,2,:] .= coord
        @views D[:,3,:] .= coord .^ 2
        @views D[:,4,:] .= sin.(4 .* coord .+ θ)
        return D
    end
    coeff = [1.,0.25,-0.07,0.42]
    trueθ = 0.23
    K = hcat(vec(one.(axis)), vec(axis), vec(axis.^2), vec(sin.(4 .* axis .+ trueθ)))
    y = repeat(K*coeff,1,batch)
    noise = fill(0.002,size(y))
    y[3,2] = NaN
    noise[5,2] = 0
    y[:,3] .= NaN
    noise[2:end,4] .= Inf
    convert_args(args...) = map(a -> to_backend(T.(a)), args)
    args = convert_args(y,noise,zeros(4,batch),fill(Inf,4,batch),
                        fill(trueθ,1,batch),fill(0.3,1,batch))
    result = solve_batch(design!, args...; initial=to_backend(zeros(T,1,batch)), tol=1e-7)
    status = Array(result.status)
    @test status == [OptimalEstimationRetrievals.BatchConverged,OptimalEstimationRetrievals.BatchConverged,
                     OptimalEstimationRetrievals.BatchNoMeasurements,OptimalEstimationRetrievals.BatchRankDeficient]
    for b in 1:2
        @test Array(result.state)[:,b] ≈ vcat(coeff,trueθ) atol=10sqrt(eps(T))
        J = hcat(K, coeff[4].*cos.(4 .* axis .+ trueθ))
        mask = isfinite.(y[:,b]) .& (noise[:,b] .> 0)
        jac = J[mask,:] ./ noise[mask,b]
        precision = Diagonal([0.,0.,0.,0.,1/0.3^2])
        cov = inv(jac'*jac + precision)
        estimated_covariance = Array(result.covariance)[:,:,b]
        @test issymmetric(estimated_covariance)
        @test estimated_covariance ≈ cov rtol=20sqrt(eps(T))
        @test Array(result.averaging_kernel)[:,:,b] ≈ cov*(jac'*jac) atol=20sqrt(eps(T))
        @test Array(result.fitted)[:,b] ≈ K*coeff atol=10sqrt(eps(T))
    end
    @test all(isnan,Array(result.covariance)[:,:,3:end])
    @test all(isnan,Array(result.state)[:,3:end])
    @test all(isnan,Array(result.fitted)[:,3:end])

    # Start at a hard bound. Probe clipping keeps all evaluations physical.
    lo = to_backend(zeros(T,1,batch))
    hi = to_backend(fill(T(0.1),1,batch))
    function bounded!(D,θ)
        all((lo .<= θ) .& (θ .<= hi)) || error("out-of-bounds evaluation")
        design!(D,θ)
    end
    for strat in (FullStepSearch(),BacktrackingSearch())
        bounded = solve_batch(bounded!, args...; initial=lo, lower=lo, upper=hi,
                              steps=T[0.0005], line_search=strat)
        @test Array(bounded.state)[5,1] == T(0.1)
        @test Array(bounded.status)[1] == OptimalEstimationRetrievals.BatchConverged
    end

    function linear!(D, _)
        @views D[:,1,:] .= 1
    end
    nolin = to_backend(zeros(T,0,batch))
    constant = solve_batch(linear!, args[1], args[2], to_backend(zeros(T,1,batch)),
                           to_backend(fill(T(Inf),1,batch)), nolin,nolin)
    @test Array(constant.state)[1,1] ≈ sum(y[:,1])/size(y,1) rtol=5sqrt(eps(T))
    @test Array(constant.status)[1] == OptimalEstimationRetrievals.BatchConverged

    # Deliberately coarse differencing reverses the local cubic slope.
    # The final uphill proposal is small in posterior units; keep the accepted MAP.
    function curved!(D, θ)
        @views D[1,1,:] .= 1
        @views D[2,1,:] .= vec(θ .- 2 .* θ.^3)
    end
    simple = convert_args(reshape(T[1,0.2],2,1), ones(T,2,1), ones(T,1,1),
                          fill(T(0.01),1,1), zeros(T,1,1), ones(T,1,1))
    # The legacy rule certifies that last, rejected trial; the default
    # resolution rule certifies the current state, whose full proposal is below
    # tol, and keeps it.
    strict = BacktrackingSearch(max_backtracks=0, cost_tolerance=0)
    tiny = solve_batch(curved!, simple...; steps=T[1], tol=1, line_search=strict, stopping=LegacyStopping())
    @test only(Array(tiny.status)) == OptimalEstimationRetrievals.BatchConverged
    @test only(Array(tiny.criterion)) == OptimalEstimationRetrievals.StopShortenedTrial
    @test Array(tiny.state)[2,1] == 0
    resolved = solve_batch(curved!, simple...; steps=T[1], tol=1, line_search=strict)
    @test only(Array(resolved.status)) == OptimalEstimationRetrievals.BatchConverged
    @test only(Array(resolved.criterion)) == OptimalEstimationRetrievals.StopStationaryWithoutDescent
    @test Array(resolved.state)[2,1] == 0
    for stopping in (LegacyStopping(), ResolutionStopping())
        uphill = solve_batch(curved!, simple...; steps=T[1], tol=1e-5, line_search=strict, stopping)
        @test only(Array(uphill.status)) == OptimalEstimationRetrievals.BatchNoDescent
    end
end

@testset "batch separable MAP" begin
    check_batch(identity)
    check_batch(identity,Float32)
end

function check_batch_active_bounds(to_backend, ::Type{T}=Float64) where T
    a, b = T[1,-1,0,0], T[-1,0,1,0]
    a_device, b_device = (to_backend(reshape(v,:,1)) for v in (a,b))
    y = 2 .+ hcat(-a, a, a + T(0.3)*b)
    lo = T[0 -Inf 0; 0 -Inf 0]
    hi = T[Inf 0 Inf; Inf 0 Inf]
    lower, upper = to_backend(lo), to_backend(hi)
    function bounded_design!(D, θ)
        all(lower .<= θ) && all(θ .<= upper) || error("out-of-bounds evaluation")
        @views D[:,1,:] .= 1
        @views D[:,2,:] .= a_device .* θ[1:1,:] .+ b_device .* θ[2:2,:]
    end
    args = map(to_backend,(y,ones(T,size(y)),zeros(T,1,3),fill(T(Inf),1,3),
                          zeros(T,2,3),fill(T(Inf),2,3)))
    result = solve_batch(bounded_design!, args...; affine_offset=true, lower, upper,
                         steps=T[0.01,0.01], tol=1e-7)
    state, fit = Array(result.state), Array(result.fitted)
    @test all(==(OptimalEstimationRetrievals.BatchConverged),Array(result.status))
    @test state ≈ T[2 2 2; 0 0 1; 0.5 -0.5 0.3] atol=100eps(T)
    @test Array(result.cost) ≈ T[1.5,1.5,0] atol=100eps(T)
    # KKT signs at the lower and upper bounds, and zero slopes on the free
    # coordinates. The last sounding must release its initially active bound.
    slope = hcat(a,b)' * (fit-y)
    @test slope[1,1] > 0
    @test slope[1,2] < 0
    @test maximum(abs,slope[2,:]) <= 100eps(T)
    @test abs(slope[1,3]) <= 100eps(T)

    function radiance_design!(D, θ)
        all(lower .<= θ) && all(θ .<= upper) || error("out-of-bounds evaluation")
        @views D[:,1,:] .= 1 .+ a_device .* θ[1:1,:] .+ b_device .* θ[2:2,:]
    end
    radiance = solve_batch(radiance_design!, args...; lower, upper,
                           steps=T[0.001,0.001], tol=1e-8)
    @test all(==(OptimalEstimationRetrievals.BatchConverged),Array(radiance.status))
    @test Array(radiance.state) ≈ T[2 2 2; 0 0 0.5; 0.25 -0.25 0.15] atol=3sqrt(eps(T))
    @test Array(radiance.cost) ≈ T[1.5,1.5,0] atol=100eps(T)
end

@testset "batch active bounds" begin
    check_batch_active_bounds(identity)
    check_batch_active_bounds(identity,Float32)
end

function check_batch_relinearization(to_backend, ::Type{T}=Float64) where T
    # The coarse centered difference of u - 2u³ at zero has the wrong sign.
    # The other coordinate is pinned to its lower bound by the third sample.
    u = T(0.125)
    one_sample = T[2, u - 2u^3, -0.3]
    y = repeat(one_sample,1,2)
    lower = to_backend(T[-Inf -Inf; 0 0])
    initial = to_backend(T[0 u; 0 0])
    function curved_bounded!(D, θ)
        @views D[1,1,:] .= 1
        @views D[2:3,1,:] .= 0
        @views D[1,2,:] .= 0
        @views @. D[2,2,:] = θ[1,:] - 2 * θ[1,:]^3
        @views D[3,2,:] .= θ[2,:]
    end
    args = map(to_backend,(y,ones(T,size(y)),zeros(T,1,2),fill(T(Inf),1,2),
                          zeros(T,2,2),fill(T(Inf),2,2)))
    config = (; affine_offset=true, initial, lower, steps=T[1,1], tol=1e-9)
    result = solve_batch(curved_bounded!,args...;config...)
    @test Array(result.status) == fill(OptimalEstimationRetrievals.BatchConverged,2)
    @test Array(result.state) ≈ T[2 2; u u; 0 0] atol=20sqrt(eps(T))
    @test Array(result.cost) ≈ fill(T(0.09),2) atol=100eps(T)
    @test Array(result.iterations)[2] == 1

    limited = solve_batch(curved_bounded!,args...;config...,max_iter=1)
    @test first(Array(limited.status)) == OptimalEstimationRetrievals.BatchIterationLimit
    @test first(Array(limited.cost)) < one_sample[2]^2 + one_sample[3]^2
    @test Array(limited.iterations) == [1,1]
end

@testset "batch relinearization at a stalled bound" begin
    check_batch_relinearization(identity)
    check_batch_relinearization(identity,Float32)
end

struct MaskedTrialDesign{F,S}
    design!::F
    full_calls::Base.RefValue{Int}
    trials::S
end

function (design::MaskedTrialDesign)(D,θ)
    design.full_calls[] += 1
    return design.design!(D,θ)
end

function OptimalEstimationRetrievals.batch_trial_design!(design::MaskedTrialDesign,D,θ,trial)
    push!(design.trials,(copy(trial.status),copy(trial.accepted)))
    fill!(D,NaN)
    for b in axes(θ,2)
        if trial.status[b] == OptimalEstimationRetrievals.BatchActive && !trial.accepted[b]
            design.design!(view(D,:,:,b:b),view(θ,:,b:b))
        end
    end
    return D
end

function check_batch_affine(to_backend, ::Type{T}=Float64) where T
    coordinates = T[0.5, 1, 1.35, 1.6, 2, 2.5, 3]
    coord = to_backend(reshape(coordinates, :, 1))
    calls = Ref(0)
    function log_design!(D, θ)
        calls[] += 1
        @views @. D[:,1,:] = 1 + 0.05 * coord * θ
        argument = coord .+ θ
        @views @. D[:,2,:] = log(ifelse(argument > 0, argument, T(NaN)))
        return D
    end
    c, f = T(0.7), T(-0.9)
    included = 2:length(coordinates)
    t = coordinates[included]
    x = @. 1 + T(0.05) * t * f
    y = repeat(vcat(T(NaN), c .* x .+ log.(t .+ f)), 1, 3)
    y[1,3] = zero(T)
    noise = fill(T(0.1),size(y))
    inputs = map(to_backend, (y, noise, zeros(T,1,3), fill(T(Inf),1,3),
                              fill(f,1,3), fill(T(10),1,3)))
    initial = to_backend(reshape(T[1,-0.94,-0.9],1,3))
    result = solve_batch(log_design!, inputs...; affine_offset=true, initial, tol=1e-7)
    @test Array(result.status) == [OptimalEstimationRetrievals.BatchConverged,
                              OptimalEstimationRetrievals.BatchConverged, OptimalEstimationRetrievals.BatchInvalidModel]
    @test size(result.state) == (2,3)
    @test size(result.covariance) == (2,2,3)
    for b in 1:2
        @test Array(result.state)[:,b] ≈ [c,f] atol=10sqrt(eps(T))
        @test Array(result.fitted)[included,b] ≈ y[included,b] atol=10sqrt(eps(T))
        @test isnan(Array(result.fitted)[1,b])
        jac = hcat(x, @. c * T(0.05) * t + inv(t + f)) ./ noise[included,b]
        precision = Diagonal(T[0,0.01])
        cov = inv(jac' * jac + precision)
        @test Array(result.covariance)[:,:,b] ≈ cov rtol=20sqrt(eps(T))
        @test Array(result.averaging_kernel)[:,:,b] ≈ cov * (jac' * jac) atol=20sqrt(eps(T))
    end
    @test all(isnan,Array(result.state)[:,3])
    @test all(isnan,Array(result.fitted)[:,3])
    @test all(isnan,Array(result.covariance)[:,:,3])
    @test isinf(Array(result.cost)[3])

    # The first full proposal leaves the logarithm's domain on a retained row.
    # Backtracking in the default fit recovers a finite proposal for this sounding.
    full_step = solve_batch(log_design!, inputs...; affine_offset=true, initial, line_search=BacktrackingSearch(max_backtracks=0))
    @test Array(full_step.status)[1] == OptimalEstimationRetrievals.BatchNoDescent
    @test Array(full_step.state)[2,1] == one(T)

    # The second sounding accepts the full proposal while the first backtracks.
    # Its posterior must use the design at its own accepted state.
    mixed = solve_batch(log_design!, inputs...; affine_offset=true, initial, max_iter=1)
    second_inputs = map(a -> a[:,2:2], inputs)
    second = solve_batch(log_design!, second_inputs...; affine_offset=true, initial=initial[:,2:2],
                         max_iter=1, line_search=BacktrackingSearch(max_backtracks=0))
    @test Array(mixed.state)[2,1] != one(T)
    @test Array(second.state)[2,1] != T(-0.94)
    @test Array(mixed.state)[:,2] ≈ vec(Array(second.state))
    @test Array(mixed.fitted)[included,2] ≈ Array(second.fitted)[included,1]
    @test Array(mixed.covariance)[:,:,2] ≈ Array(second.covariance)[:,:,1]

    if to_backend === identity
        @testset "trial-only design dispatch" begin
            OE = OptimalEstimationRetrievals
            trials = Tuple{Vector{OE.BatchFitStatus},Vector{Bool}}[]
            masked = MaskedTrialDesign(log_design!,Ref(0),trials)
            fit = solve_batch(masked,inputs...;affine_offset=true,initial,max_iter=1)
            @test isequal(fit,mixed)
            @test first(trials) == ([OE.BatchActive,OE.BatchActive,OE.BatchInvalidModel],falses(3))
            @test any(trials[2:end]) do (status,accepted)
                status[1] == OE.BatchActive && !accepted[1] &&
                    status[2] == OE.BatchActive && accepted[2] &&
                    status[3] == OE.BatchInvalidModel && !accepted[3]
            end
            # Initial design, two step probes, restored design and two posterior probes.
            @test masked.full_calls[] == 6
        end
    end

    # A large differencing step puts the minus probe outside the retained domain.
    calls[] = 0
    one_sided = solve_batch(log_design!, inputs...; affine_offset=true, steps=T[0.2], tol=1e-7)
    @test Array(one_sided.status)[1] == OptimalEstimationRetrievals.BatchConverged
    @test Array(one_sided.iterations)[1] == 1
    # One initial projection, two probes each for the step and posterior,
    # and one accepted trial. The base design needs no repeated calculation.
    @test calls[] == 6
    @test Array(one_sided.state)[:,1] ≈ [c,f] atol=10sqrt(eps(T))
    lower_probe_derivative = log1p(T(0.2)/(t[1] + f)) / T(0.2)
    derivative = [t[1]*T(0.05)*c + lower_probe_derivative;
                  @. t[2:end]*T(0.05)*c + (log(t[2:end] + f + T(0.2)) -
                                          log(t[2:end] + f - T(0.2))) / T(0.4)]
    jac = hcat(x,derivative) ./ noise[included,1]
    cov = inv(jac' * jac + Diagonal(T[0,0.01]))
    @test Array(one_sided.covariance)[:,:,1] ≈ cov rtol=20sqrt(eps(T))

    function fixed_offset!(D, _)
        @views D[:,1,:] .= 1
        @views D[:,2,:] .= coord
        return D
    end
    nolin = to_backend(zeros(T,0,1))
    linear_y = to_backend(reshape(c .+ coordinates,:,1))
    linear = solve_batch(fixed_offset!, linear_y, to_backend(noise[:,1:1]),
                         to_backend(zeros(T,1,1)), to_backend(fill(T(Inf),1,1)), nolin, nolin;
                         affine_offset=true)
    @test only(Array(linear.status)) == OptimalEstimationRetrievals.BatchConverged
    @test only(Array(linear.state)) ≈ c
    @test Array(linear.fitted) ≈ Array(linear_y)
end

@testset "batch affine MAP" begin
    check_batch_affine(identity)
    check_batch_affine(identity,Float32)
end

function check_batch_correlated_prior(to_backend, ::Type{T}=Float64) where T
    x = T.(range(-1,1;length=21))
    X = hcat(ones(T,length(x)),x)
    K = hcat(x.^2,sin.(4x),exp.(-4x.^2))
    Dlinear,Kbackend = to_backend(X),to_backend(K)
    function design!(D, θ)
        @views D[:,1:2,:] .= reshape(Dlinear,size(Dlinear)...,1)
        @views mul!(D[:,3,:],Kbackend,θ)
        return D
    end
    y = hcat(X*T[0.5,0.1] + K*T[0.3,0.4,0.3], X*T[0.8,-0.2] + K*T[0.8,0.25,0.4])
    noise = fill(T(0.14),size(y))
    y[5,2] = T(NaN)
    noise[11,1] = T(Inf)
    μc = T[0.62 0.83; 0 0]
    σc = T[0.22 0.37; Inf Inf]
    μθ = T[0.15 0.7; -0.15 0.2; 0.25 0.35]
    σθ = fill(T(0.001),size(μθ))
    # The first sounding has full prior information and cross terms.
    # The second has correlated rank-one information and a free coordinate.
    P = cat(T[8 -2 0.5; -2 4 1; 0.5 1 2],T[8 -4 0; -4 2 0; 0 0 0];dims=3)
    inputs = map(to_backend,(y,noise,μc,σc,μθ,σθ))
    prior = to_backend(P)
    result = solve_batch(design!,inputs...;nonlinear_precision=prior,affine_offset=true,
                         steps=fill(T(0.01),3),tol=1e-6)
    @test all(==(OptimalEstimationRetrievals.BatchConverged),Array(result.status))
    for b in axes(y,2)
        mask = isfinite.(y[:,b]) .& isfinite.(noise[:,b])
        M = hcat(X,K)
        jac = M[mask,:]./noise[mask,b]
        weighted_y = y[mask,b]./noise[mask,b]
        prior_precision = zeros(T,5,5)
        prior_precision[1:2,1:2] .= Diagonal(inv.(σc[:,b].^2))
        prior_precision[3:5,3:5] .= view(P,:,:,b)
        prior_mean = [μc[:,b];μθ[:,b]]
        fisher = jac'*jac
        cov = inv(Symmetric(fisher + prior_precision))
        expected = cov*(jac'*weighted_y + prior_precision*prior_mean)
        fitted = M*expected
        δ = expected-prior_mean
        cost = norm((fitted[mask]-y[mask,b])./noise[mask,b])^2 + dot(δ,prior_precision*δ)
        tolerance = T === Float32 ? 8e-4 : 1e-9
        @test Array(result.state)[:,b] ≈ expected atol=tolerance
        @test Array(result.covariance)[:,:,b] ≈ cov rtol=tolerance
        @test Array(result.averaging_kernel)[:,:,b] ≈ cov*fisher atol=tolerance
        @test Array(result.fitted)[:,b] ≈ fitted atol=tolerance
        @test Array(result.cost)[b] ≈ cost atol=tolerance
    end

    @test_throws DimensionMismatch solve_batch(design!,inputs...;nonlinear_precision=prior[:,:,1:1])
    nonsymmetric = copy(P)
    nonsymmetric[2,1,1] = 0
    @test_throws "finite, symmetric and positive semidefinite" solve_batch(design!,inputs...;
        nonlinear_precision=to_backend(nonsymmetric))
    indefinite = copy(P)
    indefinite[1,2,1] = indefinite[2,1,1] = 6
    @test_throws "finite, symmetric and positive semidefinite" solve_batch(design!,inputs...;
        nonlinear_precision=to_backend(indefinite))
end

@testset "batch correlated nonlinear prior" begin
    check_batch_correlated_prior(identity)
    check_batch_correlated_prior(identity,Float32)
end

function check_batch_prior_root(to_backend)
    T = Float32
    common_shape = [-1.,-1.,1.,1.]
    contrast_shape = [1.,-1.,-1.,1.]
    common = to_backend(T.(common_shape))
    contrast = to_backend(T.(contrast_shape))
    sensitivity = to_backend(reshape(T[1,0],1,2))
    function design!(D, θ)
        @views begin
            D[:,1,:] .= 1
            @. D[:,2,:] = common*sensitivity*(θ[1:1,:]+θ[2:2,:]) + contrast*(θ[1:1,:]-θ[2:2,:])
        end
        return D
    end
    K1 = hcat(ones(4),common_shape+contrast_shape,common_shape-contrast_shape)
    K2 = hcat(ones(4),contrast_shape,-contrast_shape)
    y = hcat(K1*[0.78,0.44,0.37],K2*[0.63,0.21,0.16])
    ρ = 1 - 3e-7
    covariance = [1. ρ; ρ 1.]
    U = T.(Matrix(inv(cholesky(Symmetric(covariance)).L)))
    root = to_backend(repeat(U,1,1,2))
    nonlinear_mean = [0.15,0.15]
    noise = 1.25
    args = map(x -> to_backend(T.(x)),(y,fill(noise,4,2),fill(0.7,1,2),ones(1,2),
                                       repeat(nonlinear_mean,1,2),ones(2,2)))
    result = solve_batch(design!,args...;nonlinear_prior_root=root,affine_offset=true,
                         steps=fill(T(0.01),2),tol=1e-6)
    @test all(==(OptimalEstimationRetrievals.BatchConverged),Array(result.status))
    S = [1. 0. 0.; 0. covariance[1,1] covariance[1,2]; 0. covariance[2,1] covariance[2,2]]
    μ = [0.7;nonlinear_mean]
    common_mode = [0.,1.,1.] / sqrt(2.)
    contrast_mode = [0.,1.,-1.] / sqrt(2.)
    for (b,K) in pairs((K1,K2))
        V = noise^2 * I + K*S*K'
        gain = (S*K') / V
        expected = μ + gain*(y[:,b]-K*μ)
        covariance = S - gain*K*S
        kernel = gain*K
        estimated_covariance = Float64.(Array(result.covariance)[:,:,b])
        estimated_kernel = Float64.(Array(result.averaging_kernel)[:,:,b])
        @test Array(result.state)[:,b] ≈ expected atol=2e-3
        @test estimated_covariance ≈ covariance rtol=4e-3
        @test estimated_kernel ≈ kernel atol=2e-3
        @test dot(common_mode,estimated_covariance*common_mode) ≈ dot(common_mode,covariance*common_mode) rtol=4e-3
        # A covariance returned in state coordinates quantizes the tiny contrast
        # variance when the common-mode variance is of order one.
        @test dot(contrast_mode,estimated_covariance*contrast_mode) ≈
            dot(contrast_mode,covariance*contrast_mode) atol=2eps(T)
        @test dot(common_mode,estimated_kernel*common_mode) ≈ dot(common_mode,kernel*common_mode) atol=2e-3
    end
    @test_throws ArgumentError solve_batch(design!,args...;nonlinear_prior_root=root,nonlinear_precision=root)
    @test_throws ArgumentError solve_batch(design!,args...;nonlinear_prior_root=root .* T(NaN))
    @test_throws DimensionMismatch solve_batch(design!,args...;nonlinear_prior_root=root[:,:,1:1])
end

@testset "batch tight covariance prior factor" check_batch_prior_root(identity)

# Analytic nonlinear Jacobians follow the same contract for any separable model.
# Each problem is solved twice, by finite differences and by its analytic
# derivative, and both must reach the same MAP state and posterior.
function compare_batch_fits(a, b, ::Type{T}; state_tol, cov_tol) where T
    @test Array(a.status) == Array(b.status)
    good = Array(a.status) .== OptimalEstimationRetrievals.BatchConverged
    sa, sb = Float64.(Array(a.state)), Float64.(Array(b.state))
    ca, cb = Float64.(Array(a.covariance)), Float64.(Array(b.covariance))
    for k in findall(good)
        sd = sqrt.(diag(ca[:,:,k]))
        @test maximum(abs.(sa[:,k] - sb[:,k]) ./ sd) <= state_tol
        @test maximum(abs.(ca[:,:,k] - cb[:,:,k]) ./ (sd*sd')) <= cov_tol
        @test Array(a.cost)[k] ≈ Array(b.cost)[k] rtol=cov_tol atol=cov_tol
    end
    return good
end

# A Gaussian line of unknown centre and log width on a constant background,
# with masked channels in soundings 1 and 4, no measurements in sounding 3 and
# an active upper bound on the centre of sounding 2.
function gaussian_line_problem(to_backend, ::Type{T}) where T
    tight = T === Float64
    x = T.(range(-3,3;length=41))
    X = to_backend(reshape(x,:,1))
    function gaussian!(D, θ)
        μ, logw = view(θ,1:1,:), view(θ,2:2,:)
        @views @. D[:,1,:] = exp(-(X-μ)^2/(2*exp(2*logw)))
        @views D[:,2,:] .= 1
        return D
    end
    calls = Ref(0)
    function gaussian_jacobian!(D, G, θ, c)
        calls[] += 1
        gaussian!(D, θ)
        μ, logw, amplitude = view(θ,1:1,:), view(θ,2:2,:), view(c,1:1,:)
        @views @. G[:,1,:] = amplitude*D[:,1,:]*(X-μ)/exp(2*logw)
        @views @. G[:,2,:] = amplitude*D[:,1,:]*(X-μ)^2/exp(2*logw)
        return nothing
    end
    batch = 4
    truth = (μ=0.4, logw=log(0.8), amplitude=2.0, background=0.3)
    y = repeat(truth.amplitude .* exp.(-(Float64.(x) .- truth.μ).^2 ./ (2*0.8^2)) .+ truth.background,1,batch)
    noise = fill(0.01,size(y))
    y[5,1] = NaN
    noise[7,1] = 0
    noise[9,4] = Inf
    y[:,3] .= NaN
    # Sounding 4 has an informative prior that pulls the centre.
    μθ = repeat([0.0,log(1.0)],1,batch)
    σθ = repeat([1.0,1.0],1,batch)
    σθ[1,4] = 0.05
    inputs = map(a -> to_backend(T.(a)),(y,noise,zeros(2,batch),fill(Inf,2,batch),μθ,σθ))
    # Sounding 2 ends at an active upper bound on the centre.
    lower = to_backend(T[-1 -1 -1 -1; -2 -2 -2 -2])
    upper = to_backend(T[1 0.2 1 1; 1 1 1 1])
    config = (; lower, upper, tol=tight ? 1e-12 : 1e-6)
    return (; x, y, noise, σθ, gaussian!, gaussian_jacobian!, calls, inputs, config)
end

function check_batch_analytic(to_backend, ::Type{T}=Float64) where T
    tight = T === Float64
    # Default differences are one-sided at an active bound, with relative
    # error near the probe size; analytic columns are exact there.
    state_tol, cov_tol = tight ? (1e-5, 1e-5) : (5e-2, 5e-2)
    (; x, y, noise, σθ, gaussian!, gaussian_jacobian!, calls, inputs, config) = gaussian_line_problem(to_backend,T)
    fd = solve_batch(gaussian!,inputs...;config...)
    analytic = solve_batch(gaussian!,inputs...;config...,nonlinear_jacobian=gaussian_jacobian!)
    @test Array(analytic.status) == [OptimalEstimationRetrievals.BatchConverged,OptimalEstimationRetrievals.BatchConverged,
                                     OptimalEstimationRetrievals.BatchNoMeasurements,OptimalEstimationRetrievals.BatchConverged]
    compare_batch_fits(analytic,fd,T;state_tol,cov_tol)
    @test Array(analytic.state)[3,2] == T(0.2)
    # The analytic posterior is the exact linearized MAP covariance.
    state = Float64.(Array(analytic.state))
    for b in (1,2,4)
        μ, w = state[3,b], exp(state[4,b])
        g = exp.(-(Float64.(x) .- μ).^2 ./ (2w^2))
        J = hcat(g, ones(length(x)), state[1,b] .* g .* (x .- μ) ./ w^2, state[1,b] .* g .* (x .- μ).^2 ./ w^2)
        mask = isfinite.(y[:,b]) .& (noise[:,b] .> 0) .& isfinite.(noise[:,b])
        jac = J[mask,:] ./ noise[mask,b]
        cov = inv(jac'jac + Diagonal([0;0;1 ./ σθ[:,b].^2]))
        @test Float64.(Array(analytic.covariance)[:,:,b]) ≈ cov rtol=tight ? 1e-9 : 2e-2
    end
    # One analytic pass per linearization: iterations plus the final posterior.
    @test calls[] == maximum(Array(analytic.iterations)) + 1
    @test_throws ArgumentError solve_batch(gaussian!,inputs...;steps=T[0.01,0.01],nonlinear_jacobian=gaussian_jacobian!)
    @test eltype((@inferred solve_batch(gaussian!,inputs...;config...,nonlinear_jacobian=gaussian_jacobian!)).state) === T

    # Log-radiance model with an offset column; the first row leaves the
    # logarithm's domain but is masked, the third sounding includes it.
    coordinates = T[0.5, 1, 1.35, 1.6, 2, 2.5, 3]
    coord = to_backend(reshape(coordinates,:,1))
    function log_design!(D, θ)
        @views @. D[:,1,:] = 1 + T(0.05) * coord * θ
        argument = coord .+ θ
        @views @. D[:,2,:] = log(ifelse(argument > 0, argument, T(NaN)))
        return D
    end
    function log_jacobian!(D, G, θ, c)
        log_design!(D, θ)
        @views @. G[:,1,:] = c * T(0.05) * coord + inv(coord + θ)
        return nothing
    end
    c, f = T(0.7), T(-0.9)
    t = coordinates[2:end]
    ylog = repeat(vcat(T(NaN), c .* (1 .+ T(0.05) .* t .* f) .+ log.(t .+ f)),1,3)
    ylog[1,3] = zero(T)
    log_inputs = map(to_backend,(ylog,fill(T(0.1),size(ylog)),zeros(T,1,3),fill(T(Inf),1,3),fill(f,1,3),fill(T(10),1,3)))
    initial = to_backend(reshape(T[1,-0.94,-0.9],1,3))
    log_tol = tight ? 1e-12 : 1e-7
    log_fd = solve_batch(log_design!,log_inputs...;affine_offset=true,initial,tol=log_tol)
    log_analytic = solve_batch(log_design!,log_inputs...;affine_offset=true,initial,tol=log_tol,nonlinear_jacobian=log_jacobian!)
    @test Array(log_analytic.status)[3] == OptimalEstimationRetrievals.BatchInvalidModel
    compare_batch_fits(log_analytic,log_fd,T;state_tol,cov_tol)
    for b in 1:2
        jac = hcat(1 .+ T(0.05) .* t .* f, @. c * T(0.05) * t + inv(t + f)) ./ T(0.1)
        cov = inv(jac'*jac + Diagonal(T[0,0.01]))
        @test Array(log_analytic.covariance)[:,:,b] ≈ cov rtol=tight ? 1e-9 : 1e-3
    end

    # Linear-in-θ model with a tight correlated prior factor and with a full
    # prior precision. The nonlinear term is the offset column, whose
    # multiplier is one, so its derivative does not involve c.
    common = to_backend(T[-1,-1,1,1])
    contrast = to_backend(T[1,-1,-1,1])
    sensitivity = to_backend(reshape(T[1,0],1,2))
    function root_design!(D, θ)
        @views begin
            D[:,1,:] .= 1
            @. D[:,2,:] = common*sensitivity*(θ[1:1,:]+θ[2:2,:]) + contrast*(θ[1:1,:]-θ[2:2,:])
        end
        return D
    end
    function root_jacobian!(D, G, θ, c)
        root_design!(D, θ)
        @views @. G[:,1,:] = common*sensitivity + contrast
        @views @. G[:,2,:] = common*sensitivity - contrast
        return nothing
    end
    K1 = hcat(ones(4),[-1.,-1,1,1]+[1.,-1,-1,1],[-1.,-1,1,1]-[1.,-1,-1,1])
    K2 = hcat(ones(4),[1.,-1,-1,1],-[1.,-1,-1,1])
    yroot = hcat(K1*[0.78,0.44,0.37],K2*[0.63,0.21,0.16])
    ρ = 1 - 3e-4
    U = T.(Matrix(inv(cholesky(Symmetric([1. ρ; ρ 1.])).L)))
    root_inputs = map(a -> to_backend(T.(a)),(yroot,fill(1.25,4,2),fill(0.7,1,2),ones(1,2),fill(0.15,2,2),ones(2,2)))
    for prior in ((;nonlinear_prior_root=to_backend(repeat(U,1,1,2))),
                  (;nonlinear_precision=to_backend(repeat(U'U,1,1,2))))
        root_fd = solve_batch(root_design!,root_inputs...;prior...,affine_offset=true,steps=fill(T(0.01),2),tol=1e-6)
        root_analytic = solve_batch(root_design!,root_inputs...;prior...,affine_offset=true,tol=1e-6,
                                    nonlinear_jacobian=root_jacobian!)
        @test all(==(OptimalEstimationRetrievals.BatchConverged),Array(root_analytic.status))
        compare_batch_fits(root_analytic,root_fd,T;state_tol,cov_tol)
        @test Array(root_analytic.averaging_kernel) ≈ Array(root_fd.averaging_kernel) rtol=cov_tol atol=cov_tol
    end
    return (; gaussian!, gaussian_jacobian!, inputs, config)
end

# A nonfinite derivative at an included channel fails only its sounding; at a
# masked channel it is ignored. Other soundings are unchanged bit for bit.
function check_batch_nonfinite_jacobian(to_backend, ::Type{T}=Float64) where T
    (; gaussian!, gaussian_jacobian!, inputs, config) = gaussian_line_problem(to_backend,T)
    clean = solve_batch(gaussian!,inputs...;config...,nonlinear_jacobian=gaussian_jacobian!)
    # Channel 5 of sounding 1 is masked; channel 10 of sounding 2 is included.
    masked, included = (row=5, sounding=1), (row=10, sounding=2)
    function poisoned(at)
        function (D, G, θ, c)
            gaussian_jacobian!(D, G, θ, c)
            view(G, at.row:at.row, 1:1, at.sounding:at.sounding) .= T(NaN)
            return nothing
        end
    end
    same(a, b, k) = isequal(Array(a.state)[:,k], Array(b.state)[:,k]) &&
                    isequal(Array(a.covariance)[:,:,k], Array(b.covariance)[:,:,k]) &&
                    isequal(Array(a.cost)[k], Array(b.cost)[k]) &&
                    isequal(Array(a.iterations)[k], Array(b.iterations)[k])
    ignored = solve_batch(gaussian!,inputs...;config...,nonlinear_jacobian=poisoned(masked))
    @test Array(ignored.status) == Array(clean.status)
    @test all(k -> same(ignored,clean,k), axes(Array(clean.state),2))
    failed = solve_batch(gaussian!,inputs...;config...,nonlinear_jacobian=poisoned(included))
    status = Array(failed.status)
    @test status[included.sounding] == OptimalEstimationRetrievals.BatchInvalidModel
    @test all(isnan, Array(failed.state)[:,included.sounding])
    others = filter(!=(included.sounding), axes(status,1))
    @test status[others] == Array(clean.status)[others]
    @test all(k -> same(failed,clean,k), others)
end

@testset "batch analytic nonlinear Jacobian" begin
    check_batch_analytic(identity)
    check_batch_analytic(identity,Float32)
    check_batch_nonfinite_jacobian(identity)
    check_batch_nonfinite_jacobian(identity,Float32)
end

# JET is loaded by runtests.jl; `@eval` defers the macro for device-only runs.
isdefined(@__MODULE__,:JET) && @eval @testset "batch analytic Jacobian optimization" begin
    for T in (Float64,Float32)
        problem = check_batch_analytic(identity,T)
        JET.@test_opt target_modules=(OptimalEstimationRetrievals,) solve_batch(problem.gaussian!,problem.inputs...;
            problem.config...,nonlinear_jacobian=problem.gaussian_jacobian!)
    end
end

# A bounded state whose optimum lies just inside its bound, under a misfit
# that keeps the cost large. From the bound the Gauss–Newton step lowers the
# cost by less than its Float32 resolution, so the legacy rule (strict decrease
# at an active, non-stationary bound) stalls; the resolution rule accepts the
# step and converges where Float64 does.
const RESOLUTION_FIXTURE = (channels=4000, offset=6e-4, misfit=2.0, frequency=37, probe=1e-3, prior_sigma=10)
function check_batch_cost_resolution(to_backend, ::Type{T}) where T
    f = RESOLUTION_FIXTURE
    x = T.(range(-1,1;length=f.channels))
    g = to_backend(reshape(x,:,1))
    # The misfit is even in x, so it is orthogonal to the state's odd signature.
    y = reshape(one(T) .+ T(f.offset) .* x .+ T.(f.misfit .* cos.(f.frequency .* x)),:,1)
    design!(D,θ) = (@views D[:,1,:] .= 1 .+ θ .* g; D)
    zero1, one1 = zeros(T,1,1), ones(T,1,1)
    inputs = map(to_backend,(y,ones(T,f.channels,1),zero1,fill(T(Inf),1,1),zero1,fill(T(f.prior_sigma),1,1)))
    fit(search,stopping) = solve_batch(design!,inputs...; initial=to_backend(zero1),lower=to_backend(zero1),
                                       upper=to_backend(one1),steps=T[f.probe],line_search=search,stopping)
    return (legacy=fit(BacktrackingSearch(),LegacyStopping()), resolution=fit(BacktrackingSearch(),ResolutionStopping()),
            strict=fit(BacktrackingSearch(cost_tolerance=0),ResolutionStopping()))
end
state_of(r) = Array(r.state)[2,1]
@testset "batch convergence at the cost resolution" begin
    reference = check_batch_cost_resolution(identity,Float64)
    for r in reference
        @test only(Array(r.status)) == OptimalEstimationRetrievals.BatchConverged
        @test only(Array(r.criterion)) == OptimalEstimationRetrievals.StopStepTolerance
    end
    # In Float64 the resolution allowance is below the cost tolerance: same fit.
    @test state_of(reference.legacy) == state_of(reference.resolution)
    single = check_batch_cost_resolution(identity,Float32)
    @test only(Array(single.legacy.status)) == OptimalEstimationRetrievals.BatchNoDescent
    @test state_of(single.legacy) == 0
    @test only(Array(single.resolution.status)) == OptimalEstimationRetrievals.BatchConverged
    @test only(Array(single.strict.status)) == OptimalEstimationRetrievals.BatchConverged
    # The criterion is that of the final, converging trial. The state lies
    # near zero, so a final trial within the absolute rounding of the scale
    # max(1, |θ|) that does not lower the cost beyond its resolution leaves it
    # unchanged and converges it as stationary.
    @test only(Array(single.strict.criterion)) in (OptimalEstimationRetrievals.StopStepTolerance,OptimalEstimationRetrievals.StopCostResolution,
                                                   OptimalEstimationRetrievals.StopStationaryWithoutDescent)
    for r in (single.resolution,single.strict)
        @test state_of(r) ≈ state_of(reference.resolution) rtol=sqrt(eps(Float32))
    end
end

# A straight-line design fitted at SNR 1/noise. Every trial evaluation after
# the first is scaled by 1 ± `relative` in an alternating pattern, as rounding
# perturbs a Float32 forward model near its optimum (`float_noise` is in units
# of eps(T)); the analytic Jacobian is exact, so proposals are not perturbed.
# `tol` is loose so that the trial noise, not the tolerance, decides the outcome.
const NOISY_TRIAL_FIXTURE = (channels=4000, slope=0.3, noise=1e-3, float_noise=64, large_noise=0.5,
                             far=0.05, bound_gap=0.002, prior_sigma=10, tol=1e-2,
                             small_slope=1e-5, unreachable_tol=1e-12)
function noisy_trial_fit(to_backend, ::Type{T}, relative; start=0, lower=-Inf, upper=Inf, tol=NOISY_TRIAL_FIXTURE.tol,
                         max_iter=12, stopping=ResolutionStopping(), slope=NOISY_TRIAL_FIXTURE.slope) where T
    f = NOISY_TRIAL_FIXTURE
    x = T.(range(-1,1;length=f.channels))
    g = to_backend(reshape(x,:,1))
    pattern = to_backend(reshape(T[iseven(i) ? 1 : -1 for i in 1:f.channels],:,1))
    y = to_backend(reshape(one(T) .+ T(slope) .* x,:,1))
    calls = Ref(0)
    function design!(D,θ)
        @views D[:,1,:] .= 1 .+ θ .* g
        (calls[] += 1) > 1 && @views(D[:,1,:] .*= 1 .+ T(relative) .* pattern)
        return D
    end
    function jacobian!(D,G,θ,c)
        @views D[:,1,:] .= 1 .+ θ .* g
        @views G[:,1,:] .= g .* c[1:1,:]
        return D
    end
    one1 = ones(T,1,1)
    inputs = map(to_backend,(Array(y),fill(T(f.noise),f.channels,1),zeros(T,1,1),fill(T(Inf),1,1),
                             fill(T(slope),1,1),fill(T(f.prior_sigma),1,1)))
    return solve_batch(design!,inputs...; initial=to_backend(T(start)*one1),lower=to_backend(T(lower)*one1),
                       upper=to_backend(T(upper)*one1),tol,max_iter,stopping,nonlinear_jacobian=jacobian!)
end
function check_batch_stationary_without_descent(to_backend, ::Type{T}) where T
    f = NOISY_TRIAL_FIXTURE
    ε = f.float_noise*eps(T)
    # (a) At the optimum, every trial costs more than the resolution allowance.
    optimum = noisy_trial_fit(to_backend,T,ε; start=f.slope)
    # (b) Away from the optimum, in the interior and at a bound whose projected
    # gradient points inward, no trial is accepted under large noise.
    interior = noisy_trial_fit(to_backend,T,f.large_noise; start=f.slope+f.far)
    inward = noisy_trial_fit(to_backend,T,f.large_noise; start=f.slope-f.far,lower=f.slope-f.far)
    # (c) The constrained optimum lies on an upper bound below the slope.
    edge = f.slope-f.bound_gap
    bound = noisy_trial_fit(to_backend,T,ε; start=edge,upper=edge)
    return (; optimum, interior, inward, bound)
end
@testset "batch convergence without descent" begin
    f = NOISY_TRIAL_FIXTURE
    fits = check_batch_stationary_without_descent(identity,Float32)
    for r in (fits.optimum,fits.bound)
        @test only(Array(r.status)) == OptimalEstimationRetrievals.BatchConverged
        @test only(Array(r.criterion)) == OptimalEstimationRetrievals.StopStationaryWithoutDescent
        @test only(Array(r.iterations)) == 1
    end
    @test state_of(fits.optimum) == Float32(f.slope)
    @test state_of(fits.bound) == Float32(f.slope-f.bound_gap)
    for r in (fits.interior,fits.inward)
        @test only(Array(r.status)) == OptimalEstimationRetrievals.BatchNoDescent
        @test only(Array(r.criterion)) == OptimalEstimationRetrievals.StopNone
    end
    @test state_of(fits.interior) == Float32(f.slope+f.far)
    @test state_of(fits.inward) == Float32(f.slope-f.far)
    # The same relative noise is below the Float64 cost tolerance: the trial is
    # accepted, but it rounds back onto the optimum and so ends the search.
    reference = check_batch_stationary_without_descent(identity,Float64)
    for r in (reference.optimum,reference.bound)
        @test only(Array(r.status)) == OptimalEstimationRetrievals.BatchConverged
        @test only(Array(r.criterion)) == OptimalEstimationRetrievals.StopStationaryWithoutDescent
        @test only(Array(r.iterations)) == 1
    end
end

# Tolerance of the Newton-decrement tests: the default of `solve_batch`.
const DECREMENT_TOL = 1e-5
@testset "batch Newton-decrement convergence" begin
    f = NOISY_TRIAL_FIXTURE
    states = 2
    # Noise-free Float32 fits converge at the default tolerance: the decrement
    # leaves out the rounding of the conditional coefficient, which no
    # iteration changes, and an unchanged trial ends the search.
    for start in (f.slope, 0, f.slope+f.far)
        r = noisy_trial_fit(identity,Float32,0; start, tol=DECREMENT_TOL)
        @test only(Array(r.status)) == OptimalEstimationRetrievals.BatchConverged
        @test only(Array(r.decrement)) <= DECREMENT_TOL*states
        @test state_of(r) ≈ f.slope rtol=4eps(Float32)
    end
    # Reviewer regression: from the optimum, no iteration limit changes the
    # outcome; the fit neither cycles nor burns its iterations.
    fits = [noisy_trial_fit(identity,Float32,0; start=f.slope, tol=DECREMENT_TOL, max_iter) for max_iter in 1:12]
    for r in fits
        @test only(Array(r.status)) == OptimalEstimationRetrievals.BatchConverged
        @test only(Array(r.iterations)) == 1
        @test Array(r.state) == Array(first(fits).state)
    end
    legacy = noisy_trial_fit(identity,Float32,0; start=f.slope, tol=DECREMENT_TOL, stopping=LegacyStopping())
    @test only(Array(legacy.status)) == OptimalEstimationRetrievals.BatchConverged
    @test only(Array(legacy.iterations)) == 2
    # Ratchet: under trial noise, a returned cost never exceeds the lowest
    # cost of a shorter run by more than one allowance.
    ε = f.float_noise*eps(Float32)
    search = BacktrackingSearch()
    runs = [noisy_trial_fit(identity,Float32,ε; start=0, tol=DECREMENT_TOL, max_iter) for max_iter in 1:12]
    costs = [only(Array(r.cost)) for r in runs]
    for m in 2:length(costs)
        best = minimum(costs[1:m-1])
        @test costs[m] <= best + OptimalEstimationRetrievals._cost_allowance(ResolutionStopping(),search,best,Float32)
        status = only(Array(runs[m].status))
        # Unconverged fits return their lowest-cost state.
        status == OptimalEstimationRetrievals.BatchConverged || @test costs[m] <= best
    end
    # The decrement is zero without nonlinear states and NaN for failed fits.
    n = 8
    y = ones(Float64,n,2)
    y[:,2] .= NaN
    linear = solve_batch((D,θ) -> (D .= 1; D), y, ones(n,2), zeros(1,2), fill(Inf,1,2), zeros(0,2), ones(0,2))
    @test Array(linear.status) == [OptimalEstimationRetrievals.BatchConverged, OptimalEstimationRetrievals.BatchNoMeasurements]
    @test Array(linear.decrement)[1] == 0 && isnan(Array(linear.decrement)[2])
end

# A nonlinear state near zero (a stretch offset δ = s − 1, a small shift) whose
# trials round back onto it. "Unchanged" is measured on the scale max(1, |θ|):
# relative to |θ| alone it never fired, so a Float32 fit whose decrement stays
# above an unreachable tolerance accepted rounding steps until its iteration
# limit (12 iterations, `BatchIterationLimit`, before the fix).
@testset "batch unchanged state near zero" begin
    f = NOISY_TRIAL_FIXTURE
    max_iter = 12
    for relative in (0, f.float_noise*eps(Float32))
        r = noisy_trial_fit(identity,Float32,relative; start=f.small_slope, slope=f.small_slope,
                            tol=f.unreachable_tol, max_iter)
        status = only(Array(r.status))
        @test status in (OptimalEstimationRetrievals.BatchConverged, OptimalEstimationRetrievals.BatchNoDescent)
        @test only(Array(r.iterations)) < max_iter
        # Resolved to the model's absolute rounding, which the state scale max(1, |θ|) sets.
        @test abs(state_of(r) - f.small_slope) <= OptimalEstimationRetrievals.UNCHANGED_STATE_ULPS*eps(Float32)
    end
    # At the default tolerance the same fit is certified at once.
    r = noisy_trial_fit(identity,Float32,0; start=f.small_slope, slope=f.small_slope, tol=DECREMENT_TOL)
    @test only(Array(r.status)) == OptimalEstimationRetrievals.BatchConverged
    @test only(Array(r.iterations)) == 1
end

@testset "batch stopping rules" begin
    OE = OptimalEstimationRetrievals
    search = BacktrackingSearch(cost_tolerance=0)
    for T in (Float32,Float64)
        cost = T(1000)
        resolution = OE.COST_RESOLUTION_MULTIPLE*eps(T)*cost
        @test OE._cost_allowance(ResolutionStopping(),search,cost,T) == resolution
        @test iszero(OE._cost_allowance(LegacyStopping(),search,cost,T))
        @test OE._cost_allowance(ResolutionStopping(),BacktrackingSearch(),cost,T) ≈ max(T(1e-6),resolution/cost)*cost
        # A converging trial that needed the resolution allowance is recorded as such.
        @test OE._stop_criterion(ResolutionStopping(),true,cost+resolution/2,cost,zero(T)) == OE.StopCostResolution
        @test OE._stop_criterion(ResolutionStopping(),true,cost,cost,zero(T)) == OE.StopStepTolerance
        @test OE._stop_criterion(LegacyStopping(),false,cost,cost,zero(T)) == OE.StopShortenedTrial
        @test OE._stop_criterion(ResolutionStopping(),false,cost,cost,zero(T)) == OE.StopStationaryWithoutDescent
        # The resolution rule accepts against the lowest cost so far, the legacy rule against the current one.
        best = cost - 2resolution
        @test OE._reference_cost(ResolutionStopping(),cost,best) == best
        @test OE._reference_cost(LegacyStopping(),cost,best) == cost
        @test !first(OE._accept_trial(search,ResolutionStopping(),cost,OE._reference_cost(ResolutionStopping(),cost,best),T))
        @test first(OE._accept_trial(search,ResolutionStopping(),cost,cost,T))
        # A trial within a few ulps of the state leaves it unchanged, whether
        # or not it lowered the cost beyond its resolution.
        state = T[1; 2;;]
        for descended in (true,false)
            @test OE._unchanged_state(1,T[nextfloat(T(2));;],state,1,descended,T)
            @test !OE._unchanged_state(1,T[2+2*OE.UNCHANGED_STATE_ULPS*eps(T(2));;],state,1,descended,T)
        end
        # Near zero, a trial that did not descend is unchanged within the
        # absolute rounding of the scale max(1, |θ|); one that descended is not.
        small = T[1; eps(T);;]
        moved = T[eps(T) + OE.UNCHANGED_STATE_ULPS*eps(T)/2;;]
        @test OE._unchanged_state(1,moved,small,1,false,T)
        @test !OE._unchanged_state(1,moved,small,1,true,T)
        @test !OE._unchanged_state(1,T[eps(T) + 2*OE.UNCHANGED_STATE_ULPS*eps(T);;],small,1,false,T)
    end
    @test_throws ArgumentError BacktrackingSearch(step_reduction=1)
    @test_throws ArgumentError ResolutionStopping(resolution_multiple=-1)
    @test batch_line_search(SafeguardedGaussNewton(max_backtracks=3)) == BacktrackingSearch(max_backtracks=3)
    @test batch_line_search(GaussNewton()) === FullStepSearch()
end
