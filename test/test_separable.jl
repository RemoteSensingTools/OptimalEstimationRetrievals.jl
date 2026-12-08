using OptimalEstimationRetrievals, LinearAlgebra, Random, Test

@testset "Separable linear/nonlinear Bayesian retrieval" begin
    Random.seed!(409)
    T = Float32
    sample = collect(T, range(0, 4; length=100))
    design! = function (design, nonlinear_state)
        decay = nonlinear_state[1]
        @views @. design[:, 1] = exp(-decay * sample)
        @views fill!(design[:, 2], one(T))
        return design
    end
    nonlinear_jacobian! = function (jacobian, nonlinear_state, coefficients)
        decay = nonlinear_state[1]
        @views @. jacobian[:, 1] =
            -coefficients[1] * sample * exp(-decay * sample)
        return jacobian
    end
    true_linear = T[2.0, 0.15]
    true_nonlinear = T[0.55]
    truth_design = Matrix{T}(undef, length(sample), 2)
    design!(truth_design, true_nonlinear)
    noise_sigma = T(0.01)
    measurement = truth_design * true_linear +
        noise_sigma * randn(T, length(sample))
    linear_prior = T[1.0, 0.0]
    nonlinear_prior = T[0.9]
    # Infinite variance is useful for an unconstrained SIF-like coefficient.
    linear_covariance = Diagonal(T[Inf, 100])
    nonlinear_covariance = Diagonal(T[2])
    measurement_covariance = Diagonal(fill(noise_sigma^2, length(sample)))

    analytic_problem = SeparableNonlinearProblem(
        design!,
        measurement,
        linear_prior,
        linear_covariance,
        nonlinear_prior,
        nonlinear_covariance,
        measurement_covariance;
        nonlinear_jacobian=nonlinear_jacobian!,
        initial=T[0.35],
        lower=T[0.1],
        upper=T[1.5],
    )
    analytic = solve(
        analytic_problem,
        LevenbergMarquardt(max_iter=40, tol=1e-4),
    )
    @test analytic.converged
    @test analytic.x̂[1:2] ≈ true_linear atol=0.03
    @test analytic.x̂[3] ≈ true_nonlinear[1] atol=0.03
    @test 0 < degrees_of_freedom(analytic) < 3
    @test measurement_degrees_of_freedom(analytic) ≈
        length(sample) - degrees_of_freedom(analytic)
    @test analytic.χ² < 2

    finite_difference_problem = SeparableNonlinearProblem(
        design!,
        measurement,
        linear_prior,
        linear_covariance,
        nonlinear_prior,
        nonlinear_covariance,
        measurement_covariance;
        initial=T[0.35],
        lower=T[0.1],
        upper=T[1.5],
        finite_difference_step=T(2e-3),
    )
    finite_difference = solve(
        finite_difference_problem,
        LevenbergMarquardt(max_iter=40, tol=1e-4),
    )
    @test finite_difference.converged
    @test finite_difference.x̂ ≈ analytic.x̂ atol=3e-3

    safeguarded = solve(
        analytic_problem,
        SafeguardedGaussNewton(max_iter=40, tol=1e-4),
    )
    @test safeguarded.converged
    @test safeguarded.x̂ ≈ analytic.x̂ atol=3e-3
    @test safeguarded.χ² ≈ analytic.χ² rtol=2e-3

    @test_throws ArgumentError solve(
        analytic_problem,
        SafeguardedGaussNewton(step_reduction=1.0),
    )

    workspace = allocate_workspace(
        analytic_problem,
        LevenbergMarquardt(max_iter=40, tol=1e-4),
    )
    reused = InverseSolution(analytic_problem)
    solve!(
        reused,
        analytic_problem,
        LevenbergMarquardt(max_iter=40, tol=1e-4),
        workspace,
    )
    allocation = @allocated solve!(
        reused,
        analytic_problem,
        LevenbergMarquardt(max_iter=40, tol=1e-4),
        workspace,
    )
    @test allocation < 500_000

    @test_throws ArgumentError SeparableNonlinearProblem(
        design!,
        measurement,
        linear_prior,
        linear_covariance,
        nonlinear_prior,
        nonlinear_covariance,
        measurement_covariance;
        initial=T[2],
        lower=T[0.1],
        upper=T[1.5],
    )
end
