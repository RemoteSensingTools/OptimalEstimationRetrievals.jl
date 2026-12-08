using OptimalEstimationRetrievals, LinearAlgebra, Random, Test

@testset "Fixed-gain repeated Bayesian retrieval" begin
    Random.seed!(310)
    n, m = 120, 7
    K = randn(Float32, n, m)
    xₐ = zeros(Float32, m)
    Sₐ = Diagonal(Float32[Inf, 4, 2, 1, 0.5, 0.25, 0.1])
    Sₑ = Diagonal(fill(Float32(0.03)^2, n))
    y₁ = K * randn(Float32, m) + Float32(0.03) * randn(Float32, n)
    y₂ = K * randn(Float32, m) + Float32(0.03) * randn(Float32, n)
    problem = BayesianLinearProblem(K, y₁, xₐ, Sₐ, Sₑ)
    plan = prepare_fixed_gain(problem, RodgersQR())

    for y in (y₁, y₂)
        reference = solve(
            BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ),
            RodgersQR(),
        )
        fixed = solve(plan, y)
        @test fixed.x̂ ≈ reference.x̂ rtol=2f-5
        @test fixed.Ŝ ≈ reference.Ŝ rtol=2f-5
        @test fixed.A ≈ reference.A rtol=2f-5
        @test fixed.χ² ≈ reference.χ² rtol=2f-5
    end

    solution = InverseSolution{Float32}(n, m)
    solve!(solution, plan, y₂)
    @test (@allocated solve!(solution, plan, y₂)) == 0

    @testset "Float32 UniformScaling covariances" begin
        uniform_problem = BayesianLinearProblem(
            K,
            y₁,
            xₐ,
            2f0I,
            Float32(0.03)^2 * I,
        )
        qr_solution = solve(uniform_problem, RodgersQR())
        normal_solution = solve(uniform_problem, RodgersNormal())
        uniform_plan = prepare_fixed_gain(uniform_problem)
        fixed_solution = solve(uniform_plan, y₁)
        @test eltype(qr_solution.x̂) === Float32
        @test qr_solution.x̂ ≈ normal_solution.x̂ rtol=3f-5
        @test qr_solution.x̂ ≈ fixed_solution.x̂ rtol=3f-5
        @test qr_solution.χ² ≈ fixed_solution.χ² rtol=3f-5
    end
end
