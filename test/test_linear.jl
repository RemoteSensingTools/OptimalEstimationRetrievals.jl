using OptimalEstimationRetrievals, LinearAlgebra, Random, Test

@testset "LinearProblem — unweighted, diagonal Sₑ, dense Sₑ" begin
    Random.seed!(42)
    n, m = 100, 5
    K = randn(n, m)
    xtrue = randn(m)
    y = K * xtrue + 0.01 * randn(n)

    @testset "unweighted" begin
        prob = LinearProblem(K, y)
        sol = solve(prob)
        @test isapprox(sol.x̂, K \ y; rtol=1.0e-10)
        @test sol.converged
        @test sol.iterations == 1
        @test sol.χ² > 0
    end

    @testset "diagonal Sₑ" begin
        σ = 0.01 .+ rand(n)
        prob = LinearProblem(K, y; Sₑ=Diagonal(σ .^ 2))
        sol = solve(prob)
        W = Diagonal(1.0 ./ σ)
        @test isapprox(sol.x̂, (W * K) \ (W * y); rtol=1.0e-10)
    end

    @testset "dense symmetric Sₑ" begin
        A = randn(n, n)
        Sₑ = A * A' + 0.1 * I
        prob = LinearProblem(K, y; Sₑ=Sₑ)
        sol = solve(prob)
        C = cholesky(Symmetric(Matrix(Sₑ)))
        @test isapprox(sol.x̂, (C.L \ K) \ (C.L \ y); rtol=1.0e-9)
    end

    @testset "solve! reuses workspace" begin
        prob = LinearProblem(K, y)
        sol = InverseSolution(prob)
        ws = allocate_workspace(prob, nothing)
        solve!(sol, prob, nothing, ws)
        # second call should not allocate the workspace
        a = @allocated solve!(sol, prob, nothing, ws)
        @test a < 1_000_000   # bulk of allocs come from `qr`; tighten later if we switch to qr!
    end
end
