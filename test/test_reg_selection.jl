using OptimalEstimationRetrievals, LinearAlgebra, Random, Test

# Simulate the classic "Shaw" ill-posed problem (1D integral equation, discretized).
function shaw_problem(n)
    h = π / n
    K = zeros(n, n)
    x = zeros(n)
    @inbounds for i in 1:n
        si = (i - 0.5) * h - π / 2
        for j in 1:n
            sj = (j - 0.5) * h - π / 2
            arg = π * (sin(si) + sin(sj))
            K[i, j] = (cos(si) + cos(sj))^2 *
                       (abs(arg) < 1.0e-12 ? 1.0 : (sin(arg) / arg)^2) * h
        end
        x[i] = 2 * exp(-6 * (si - 0.8)^2) + exp(-2 * (si + 0.5)^2)
    end
    y = K * x
    return K, x, y
end

@testset "Regularization parameter selection" begin
    Random.seed!(2024)
    n = 32
    K, xtrue, y_clean = shaw_problem(n)
    σ_noise = 1.0e-3 * norm(y_clean) / sqrt(n)
    y = y_clean .+ σ_noise .* randn(n)
    prob = LinearProblem(K, y)

    @testset "L-curve picks reasonable α (TikhonovL2)" begin
        sol = solve(prob, TikhonovL2(LCurve(; n=40, range=(1.0e-8, 1.0e2))))
        # Reconstructed x is close to truth
        err = norm(sol.x̂ - xtrue) / norm(xtrue)
        @test err < 0.3        # smooth problems regularize well
        @test sol.converged
    end

    @testset "GCV picks reasonable α (TikhonovL2)" begin
        sol = solve(prob, TikhonovL2(GCV(; n=60, range=(1.0e-8, 1.0e2))))
        err = norm(sol.x̂ - xtrue) / norm(xtrue)
        @test err < 0.3
    end

    @testset "Discrepancy principle exact-match residual" begin
        sol = solve(prob, TikhonovL2(DiscrepancyPrinciple(σ_noise)))
        # Residual should be close to noise level σ √n.
        @test isapprox(norm(sol.r), σ_noise * sqrt(n); rtol=0.2)
    end

    @testset "Smoothness + L-curve (brute-force path)" begin
        sol = solve(prob, TikhonovSmoothness(LCurve(; n=12, range=(1.0e-6, 1.0e1)); order=2))
        err = norm(sol.x̂ - xtrue) / norm(xtrue)
        @test err < 0.5
    end
end
