using Test, OptimalEstimation, LinearAlgebra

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
    @test status == [OptimalEstimation.BatchConverged,OptimalEstimation.BatchConverged,
                     OptimalEstimation.BatchNoMeasurements,OptimalEstimation.BatchRankDeficient]
    for b in 1:2
        @test Array(result.state)[:,b] ≈ vcat(coeff,trueθ) atol=10sqrt(eps(T))
        J = hcat(K, coeff[4].*cos.(4 .* axis .+ trueθ))
        mask = isfinite.(y[:,b]) .& (noise[:,b] .> 0)
        jac = J[mask,:] ./ noise[mask,b]
        precision = Diagonal([0.,0.,0.,0.,1/0.3^2])
        cov = inv(jac'*jac + precision)
        @test Array(result.covariance)[:,:,b] ≈ cov rtol=20sqrt(eps(T))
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
    for strat in (:gauss_newton,:safeguarded)
        bounded = solve_batch(bounded!, args...; initial=lo, lower=lo, upper=hi,
                              steps=T[0.0005], strategy=strat)
        @test Array(bounded.state)[5,1] == T(0.1)
        @test Array(bounded.status)[1] == OptimalEstimation.BatchConverged
    end

    function linear!(D, _)
        @views D[:,1,:] .= 1
    end
    nolin = to_backend(zeros(T,0,batch))
    constant = solve_batch(linear!, args[1], args[2], to_backend(zeros(T,1,batch)),
                           to_backend(fill(T(Inf),1,batch)), nolin,nolin)
    @test Array(constant.state)[1,1] ≈ sum(y[:,1])/size(y,1) rtol=5sqrt(eps(T))
    @test Array(constant.status)[1] == OptimalEstimation.BatchConverged

    # Deliberately coarse differencing reverses the local cubic slope.
    # The final uphill proposal is small in posterior units; keep the accepted MAP.
    function curved!(D, θ)
        @views D[1,1,:] .= 1
        @views D[2,1,:] .= vec(θ .- 2 .* θ.^3)
    end
    simple = convert_args(reshape(T[1,0.2],2,1), ones(T,2,1), ones(T,1,1),
                          fill(T(0.01),1,1), zeros(T,1,1), ones(T,1,1))
    tiny = solve_batch(curved!, simple...; steps=T[1], tol=1, cost_tolerance=0, max_backtracks=0)
    @test only(Array(tiny.status)) == OptimalEstimation.BatchConverged
    @test Array(tiny.state)[2,1] == 0
    uphill = solve_batch(curved!, simple...; steps=T[1], tol=1e-5, cost_tolerance=0, max_backtracks=0)
    @test only(Array(uphill.status)) == OptimalEstimation.BatchNoDescent
end

@testset "batch separable MAP" begin
    check_batch(identity)
    check_batch(identity,Float32)
end
