using OptimalEstimationRetrievals, LinearAlgebra, Random, Test

@testset "Extensions" begin
    Random.seed!(2026)

    @testset "ForwardDiffJacobian via extension" begin
        using ForwardDiff
        t = collect(range(0.0, 5.0; length=40))
        F!(out, x) = (@. out = x[1] * exp(-x[2] * t); out)
        x = [2.0, 0.3]
        n, m = length(t), length(x)
        J_ref = Matrix{Float64}(undef, n, m)
        @inbounds for i in eachindex(t)
            e = exp(-x[2] * t[i])
            J_ref[i, 1] = e
            J_ref[i, 2] = -x[1] * t[i] * e
        end
        ws = (Fx_pert=Vector{Float64}(undef, n),
              jac_scratch=Vector{Float64}(undef, m))
        J = similar(J_ref)
        OptimalEstimationRetrievals.jacobian!(J, ForwardDiffJacobian(), F!, x, ws)
        @test isapprox(J, J_ref; rtol=1.0e-12)
    end

    @testset "NNLS via extension" begin
        using NonNegLeastSquares
        n, m = 60, 10
        K = abs.(randn(n, m)) .+ 0.1
        xtrue = max.(randn(m), 0.0)
        y = K * xtrue .+ 0.01 .* randn(n)
        prob = LinearProblem(K, y)
        sol = solve(prob, NNLS())
        @test all(≥(-1.0e-10), sol.x̂)        # non-negativity enforced
        @test norm(sol.r) ≤ 2 * norm(K * xtrue - y) + 0.5
        @test sol.converged
    end

    @testset "BoxConstrained via extension (JuMP + OSQP)" begin
        using JuMP, OSQP
        n, m = 50, 6
        K = randn(n, m)
        xtrue = clamp.(randn(m), -1.0, 1.0)
        y = K * xtrue .+ 0.02 .* randn(n)
        prob = LinearProblem(K, y)
        sol = solve(prob, BoxConstrained(-1.0, 1.0))
        @test all(≥(-1.0e-6), sol.x̂ .+ 1.0)
        @test all(≤(1.0e-6),  sol.x̂ .- 1.0)
        @test sol.converged
    end

    @testset "L1Regularized (built-in FISTA)" begin
        n, m = 100, 20
        K = randn(n, m)
        # Sparse ground truth
        xtrue = zeros(m); xtrue[[2, 7, 15]] .= [1.5, -2.0, 0.8]
        y = K * xtrue .+ 0.05 .* randn(n)
        prob = LinearProblem(K, y)
        sol = solve(prob, L1Regularized(0.5; max_iter=2000, tol=1.0e-8))
        nz = findall(>(0.05), abs.(sol.x̂))
        @test issubset(nz, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                            11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
        # Significant support detected
        @test count(>(0.1), abs.(sol.x̂)) ≤ 8
        @test sol.converged
    end
end
