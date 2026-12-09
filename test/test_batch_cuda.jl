# Run with CUDA available on LOAD_PATH and a supported device.
using CUDA
CUDA.functional() || error("A working CUDA device is required for this test")
CUDA.allowscalar(false)
include("test_batch.jl")

@testset "CUDA QR covers a partially filled final block" begin
    processors = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    batch = 2 * processors + 1
    truth = Float32.(1:batch)
    observations = CuArray(repeat(reshape(truth, 1, :), 4, 1))
    no_states = CUDA.zeros(Float32, 0, batch)
    design!(D, θ) = fill!(D, 1f0)
    fit = solve_batch(design!, observations, CUDA.ones(Float32, 4, batch),
                      CUDA.zeros(Float32, 1, batch), CuArray(fill(Inf32, 1, batch)),
                      no_states, no_states)
    @test all(==(OptimalEstimationRetrievals.BatchConverged), Array(fit.status))
    @test vec(Array(fit.state)) ≈ truth
end

@testset "CUDA batch separable MAP" begin
    check_batch(CuArray)
    check_batch(CuArray,Float32)
    check_batch_active_bounds(CuArray)
    check_batch_active_bounds(CuArray,Float32)
    check_batch_relinearization(CuArray)
    check_batch_relinearization(CuArray,Float32)
    check_batch_affine(CuArray)
    check_batch_affine(CuArray,Float32)
    check_batch_correlated_prior(CuArray)
    check_batch_correlated_prior(CuArray,Float32)
    check_batch_prior_root(CuArray)
    # The device fit matches the host fit of each stopping rule.
    for T in (Float32,Float64)
        host, device = check_batch_cost_resolution(identity,T), check_batch_cost_resolution(CuArray,T)
        for rule in keys(host)
            @test Array(device[rule].status) == Array(host[rule].status)
            @test Array(device[rule].criterion) == Array(host[rule].criterion)
            @test state_of(device[rule]) ≈ state_of(host[rule]) rtol=sqrt(eps(T))
        end
    end
end
@testset "CUDA batch convergence without descent" begin
    host, device = check_batch_stationary_without_descent(identity,Float32), check_batch_stationary_without_descent(CuArray,Float32)
    for case in keys(host)
        @test Array(device[case].status) == Array(host[case].status)
        @test Array(device[case].criterion) == Array(host[case].criterion)
        @test state_of(device[case]) == state_of(host[case])
    end
end
@testset "CUDA batch Newton-decrement convergence" begin
    f = NOISY_TRIAL_FIXTURE
    for start in (f.slope, 0)
        host = noisy_trial_fit(identity,Float32,0; start, tol=DECREMENT_TOL)
        device = noisy_trial_fit(CuArray,Float32,0; start, tol=DECREMENT_TOL)
        @test only(Array(device.status)) == OptimalEstimationRetrievals.BatchConverged
        @test only(Array(device.decrement)) <= 2DECREMENT_TOL
        @test state_of(device) ≈ state_of(host) rtol=4eps(Float32)
    end
end
@testset "CUDA batch unchanged state near zero" begin
    f = NOISY_TRIAL_FIXTURE
    max_iter = 12
    for relative in (0, f.float_noise*eps(Float32))
        device = noisy_trial_fit(CuArray,Float32,relative; start=f.small_slope, slope=f.small_slope,
                                 tol=f.unreachable_tol, max_iter)
        @test only(Array(device.status)) in (OptimalEstimationRetrievals.BatchConverged, OptimalEstimationRetrievals.BatchNoDescent)
        @test only(Array(device.iterations)) < max_iter
        @test abs(state_of(device) - f.small_slope) <= OptimalEstimationRetrievals.UNCHANGED_STATE_ULPS*eps(Float32)
    end
end
@testset "CUDA batch analytic nonlinear Jacobian" begin
    check_batch_analytic(CuArray)
    check_batch_analytic(CuArray,Float32)
    check_batch_nonfinite_jacobian(CuArray)
    check_batch_nonfinite_jacobian(CuArray,Float32)
end
