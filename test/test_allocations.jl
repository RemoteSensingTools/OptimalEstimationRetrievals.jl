using OptimalEstimationRetrievals, LinearAlgebra, Random, Test

# Allocation regression tests: solve! on a preallocated workspace must allocate
# only a bounded amount of memory per call (factorization scratch only). These
# are not strict "zero alloc" tests; they guard against accidentally re-allocating
# large workspace matrices.

@testset "Allocation regression — solve! with workspace" begin
    Random.seed!(2026)

    @testset "RodgersQR — diagonal Sₐ, Sₑ" begin
        n, m = 200, 10
        K = randn(n, m)
        y = randn(n); xₐ = zeros(m)
        Sₐ = Diagonal(fill(1.0, m))
        Sₑ = Diagonal(fill(0.01, n))
        prob = BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)
        ws = allocate_workspace(prob, RodgersQR())
        sol = InverseSolution(prob)
        solve!(sol, prob, RodgersQR(), ws)            # warmup
        a = @allocated solve!(sol, prob, RodgersQR(), ws)
        @test a < 100_000        # qr! + a few small temps; problem-size dependent
    end

    @testset "RodgersNormal — diagonal Sₐ, Sₑ" begin
        n, m = 200, 10
        K = randn(n, m); y = randn(n); xₐ = zeros(m)
        Sₐ = Diagonal(fill(1.0, m)); Sₑ = Diagonal(fill(0.01, n))
        prob = BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)
        ws = allocate_workspace(prob, RodgersNormal())
        sol = InverseSolution(prob)
        solve!(sol, prob, RodgersNormal(), ws)
        a = @allocated solve!(sol, prob, RodgersNormal(), ws)
        @test a < 50_000
    end

    @testset "Linear LSQ" begin
        n, m = 200, 10
        prob = LinearProblem(randn(n, m), randn(n))
        ws = allocate_workspace(prob)
        sol = InverseSolution(prob)
        solve!(sol, prob, nothing, ws)
        a = @allocated solve!(sol, prob, nothing, ws)
        @test a < 50_000
    end
end
