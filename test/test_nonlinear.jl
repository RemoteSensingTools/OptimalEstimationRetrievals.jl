using OptimalEstimationRetrievals, LinearAlgebra, Random, Test
include("test_utils.jl")

@testset "Nonlinear iteration" begin
    Random.seed!(2025)
    t = collect(range(0.0, 5.0; length=80))
    F = ExpDecay(t)
    xtrue = [2.0, 0.5]
    σ_y = 0.02
    y = zeros(length(t)); F(y, xtrue); y .+= σ_y .* randn(length(t))

    # Close-ish starting guess — pure GN is locally convergent only.
    xₐ = [1.7, 0.4]
    Sₐ = Diagonal([10.0, 10.0])
    Sₑ = Diagonal(fill(σ_y^2, length(t)))

    @testset "GaussNewton with AnalyticJacobian" begin
        jac = AnalyticJacobian((J, x) -> expdecay_jac!(J, x, t))
        prob = NonlinearProblem(F, y, xₐ, Sₐ, Sₑ; jacobian=jac)
        sol = solve(prob, GaussNewton(; max_iter=20, tol=1.0e-3))
        @test sol.converged
        @test sol.iterations < 15
        @test isapprox(sol.x̂, xtrue; atol=0.05)
    end

    @testset "GaussNewton with FiniteDiffJacobian" begin
        prob = NonlinearProblem(F, y, xₐ, Sₐ, Sₑ; jacobian=FiniteDiffJacobian())
        sol = solve(prob, GaussNewton(; max_iter=20, tol=1.0e-3))
        @test sol.converged
        @test isapprox(sol.x̂, xtrue; atol=0.05)
    end

    @testset "LevenbergMarquardt converges from realistic start" begin
        # Realistic moderately-poor start; pure GN would oscillate, LM is stable.
        xₐ_lm = [1.0, 1.0]
        jac = AnalyticJacobian((J, x) -> expdecay_jac!(J, x, t))
        prob = NonlinearProblem(F, y, xₐ_lm, Sₐ, Sₑ; jacobian=jac)
        sol = solve(prob, LevenbergMarquardt(; max_iter=100, tol=1.0e-3,
                                              λ_init=1.0e-2))
        @test sol.converged
        @test isapprox(sol.x̂, xtrue; atol=0.1)
    end

    @testset "Posterior diagnostics from nonlinear solve" begin
        jac = AnalyticJacobian((J, x) -> expdecay_jac!(J, x, t))
        prob = NonlinearProblem(F, y, xₐ, Sₐ, Sₑ; jacobian=jac)
        sol = solve(prob, GaussNewton(; tol=1.0e-4))
        @test size(sol.Ŝ) == (2, 2)
        @test all(>(0), eigvals(Symmetric(Matrix(sol.Ŝ))))
        @test degrees_of_freedom(sol) > 0
        @test sol.χ² > 0

        # Diagnostics must describe the accepted final linearization, not the
        # previous nonlinear iterate.
        Jfinal = zeros(length(t), length(xₐ))
        expdecay_jac!(Jfinal, sol.x̂, t)
        Ffinal = similar(y)
        F(Ffinal, sol.x̂)
        y_effective = y - Ffinal + Jfinal * sol.x̂
        reference = solve(
            BayesianLinearProblem(Jfinal, y_effective, xₐ, Sₐ, Sₑ),
            RodgersQR(),
        )
        @test sol.A ≈ reference.A rtol=1e-10
        @test sol.G ≈ reference.G rtol=1e-10
        @test sol.Ŝ ≈ reference.Ŝ rtol=1e-10
    end

    @testset "Initial guess is independent of prior and respects bounds" begin
        jac = AnalyticJacobian((J, x) -> expdecay_jac!(J, x, t))
        prob = NonlinearProblem(
            F, y, [0.7, 1.2], Sₐ, Sₑ;
            jacobian=jac,
            initial=[1.8, 0.45],
            lower=[0.0, 0.1],
            upper=[3.0, 0.8],
        )
        sol = solve(prob, LevenbergMarquardt(; max_iter=100, tol=1e-3))
        @test sol.converged
        @test all((prob.lower .<= sol.x̂) .& (sol.x̂ .<= prob.upper))
        @test sol.x̂ ≈ xtrue atol=0.1
        original_prior = copy(prob.xₐ)
        warm_start = [1.9, 0.5]
        set_initial_guess!(prob, warm_start)
        @test @allocated(set_initial_guess!(prob, warm_start)) == 0
        @test prob.x₀ == [1.9, 0.5]
        @test prob.xₐ == original_prior
        @test_throws ArgumentError set_initial_guess!(prob, [9.0, 0.5])
        @test_throws ArgumentError NonlinearProblem(
            F, y, xₐ, Sₐ, Sₑ; initial=[10.0, 0.5], upper=[3.0, 1.0],
        )
    end
end
