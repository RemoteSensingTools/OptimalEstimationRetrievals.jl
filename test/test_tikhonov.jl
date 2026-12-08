using OptimalEstimationRetrievals, LinearAlgebra, Random, SparseArrays, Test

@testset "TikhonovL2" begin
    Random.seed!(33)
    n, m = 80, 12
    K = randn(n, m)
    xtrue = randn(m)
    y = K * xtrue .+ 0.05 .* randn(n)

    @testset "α = 0 ≡ plain LSQ" begin
        prob = LinearProblem(K, y)
        sol_t = solve(prob, TikhonovL2(1.0e-12))
        sol_l = solve(prob)
        @test isapprox(sol_t.x̂, sol_l.x̂; rtol=1.0e-6)
    end

    @testset "Closed-form vs normal equations" begin
        α = 0.5
        prob = LinearProblem(K, y)
        sol = solve(prob, TikhonovL2(α))
        x_ref = (K' * K + α^2 * I) \ (K' * y)
        @test isapprox(sol.x̂, x_ref; rtol=1.0e-8)
    end

    @testset "Tikhonov with prior xₐ ≠ 0" begin
        α = 0.5
        xₐ = randn(m)
        prob = LinearProblem(K, y)
        sol = solve(prob, TikhonovL2(α; xₐ=xₐ))
        x_ref = (K' * K + α^2 * I) \ (K' * y + α^2 * xₐ)
        @test isapprox(sol.x̂, x_ref; rtol=1.0e-8)
    end

    @testset "Tikhonov with diagonal Sₑ" begin
        α = 0.5
        σ = 0.05 .+ 0.1 .* rand(n)
        Sₑ = Diagonal(σ .^ 2)
        prob = LinearProblem(K, y; Sₑ=Sₑ)
        sol = solve(prob, TikhonovL2(α))
        W = Diagonal(1.0 ./ σ)
        x_ref = ((W * K)' * (W * K) + α^2 * I) \ ((W * K)' * (W * y))
        @test isapprox(sol.x̂, x_ref; rtol=1.0e-8)
    end
end

@testset "TikhonovSmoothness" begin
    Random.seed!(77)
    m = 30
    n = 60
    # Build a piecewise-linear K so smoothness regularization recovers smooth x
    K = randn(n, m)
    # smooth ground truth
    xtrue = [sin(2π * i / m) for i in 1:m]
    y = K * xtrue .+ 0.05 .* randn(n)

    @testset "1st-order smoothness" begin
        α = 0.5
        prob = LinearProblem(K, y)
        sol = solve(prob, TikhonovSmoothness(α; order=1))
        L = OptimalEstimationRetrievals.diff_operator(m, 1)
        x_ref = (K' * K + α^2 * Matrix(L)' * Matrix(L)) \ (K' * y)
        @test isapprox(sol.x̂, x_ref; rtol=1.0e-8)
    end

    @testset "2nd-order smoothness" begin
        α = 1.0
        prob = LinearProblem(K, y)
        sol = solve(prob, TikhonovSmoothness(α; order=2))
        L = OptimalEstimationRetrievals.diff_operator(m, 2)
        x_ref = (K' * K + α^2 * Matrix(L)' * Matrix(L)) \ (K' * y)
        @test isapprox(sol.x̂, x_ref; rtol=1.0e-8)
    end

    @testset "Smoothness with Sₑ weighting" begin
        α = 0.5
        σ = 0.05 .+ 0.05 .* rand(n)
        prob = LinearProblem(K, y; Sₑ=Diagonal(σ .^ 2))
        sol = solve(prob, TikhonovSmoothness(α; order=2))
        W = Diagonal(1.0 ./ σ)
        L = OptimalEstimationRetrievals.diff_operator(m, 2)
        x_ref = ((W * K)' * (W * K) + α^2 * Matrix(L)' * Matrix(L)) \
                 ((W * K)' * (W * y))
        @test isapprox(sol.x̂, x_ref; rtol=1.0e-8)
    end
end
