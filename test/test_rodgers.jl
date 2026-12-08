using OptimalEstimationRetrievals, LinearAlgebra, Random, Test

@testset "BayesianLinearProblem — Rodgers solvers" begin
    Random.seed!(7)
    n, m = 200, 8
    K = randn(n, m)
    xtrue = randn(m)
    xₐ = zeros(m)
    σ_y = 0.05
    y = K * xtrue .+ σ_y .* randn(n)

    Sₐ_diag = Diagonal(fill(1.0, m))
    Sₑ_diag = Diagonal(fill(σ_y^2, n))

    # Reference closed-form solution
    SeInvK = Sₑ_diag \ K
    M = K' * SeInvK + inv(Sₐ_diag)
    rhs = K' * (Sₑ_diag \ (y - K * xₐ))
    Δx_ref = M \ rhs
    x_ref = xₐ + Δx_ref
    Ŝ_ref = inv(Symmetric(M))
    A_ref = Ŝ_ref * (K' * SeInvK)

    @testset "RodgersQR (diagonal Sₐ, Sₑ)" begin
        prob = BayesianLinearProblem(K, y, xₐ, Sₐ_diag, Sₑ_diag)
        sol = solve(prob, RodgersQR())
        @test isapprox(sol.x̂, x_ref; rtol=1.0e-9)
        @test isapprox(sol.Ŝ, Ŝ_ref; rtol=1.0e-7, atol=1.0e-10)
        @test isapprox(sol.A, A_ref; rtol=1.0e-7, atol=1.0e-10)
        @test sol.dof ≈ tr(A_ref) rtol=1.0e-7
        @test sol.converged
        @test sol.iterations == 1
    end

    @testset "RodgersNormal (diagonal Sₐ, Sₑ)" begin
        prob = BayesianLinearProblem(K, y, xₐ, Sₐ_diag, Sₑ_diag)
        sol = solve(prob, RodgersNormal())
        @test isapprox(sol.x̂, x_ref; rtol=1.0e-9)
        @test isapprox(sol.Ŝ, Ŝ_ref; rtol=1.0e-7, atol=1.0e-10)
        @test isapprox(sol.A, A_ref; rtol=1.0e-7, atol=1.0e-10)
    end

    @testset "QR ≡ Normal (well-conditioned)" begin
        prob = BayesianLinearProblem(K, y, xₐ, Sₐ_diag, Sₑ_diag)
        s1 = solve(prob, RodgersQR())
        s2 = solve(prob, RodgersNormal())
        @test isapprox(s1.x̂, s2.x̂; rtol=1.0e-9)
        @test isapprox(s1.Ŝ, s2.Ŝ; rtol=1.0e-7, atol=1.0e-10)
    end

    @testset "Dense Sₐ, Sₑ" begin
        Random.seed!(11)
        U = randn(n, n); Sₑ = Symmetric(U * U' / n + I)
        V = randn(m, m); Sₐ = Symmetric(V * V' / m + I)
        prob = BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)
        sol = solve(prob, RodgersQR())
        # Closed-form reference
        M = K' * (Sₑ \ K) + inv(Sₐ)
        Δx_ref = M \ (K' * (Sₑ \ (y - K * xₐ)))
        @test isapprox(sol.x̂, xₐ + Δx_ref; rtol=1.0e-8)
        sol2 = solve(prob, RodgersNormal())
        @test isapprox(sol.x̂, sol2.x̂; rtol=1.0e-8)
    end

    @testset "Ill-conditioned: QR more accurate than Normal" begin
        # Construct K with bad conditioning. Compare each Float64 solver to the
        # *exact* Bayesian estimator computed in BigFloat — QR should be closer.
        Random.seed!(101)
        m_ill = 6
        n_ill = 50
        U_, _ = qr(randn(n_ill, m_ill))
        V_, _ = qr(randn(m_ill, m_ill))
        σs = [10.0^(-2k) for k in 0:m_ill-1]
        K_ill = Matrix(U_)[:, 1:m_ill] * Diagonal(σs) * Matrix(V_)
        xtrue = randn(m_ill)
        y_ill = K_ill * xtrue .+ 1.0e-8 .* randn(n_ill)
        Sₐ_i = Diagonal(fill(1.0, m_ill))
        Sₑ_i = Diagonal(fill(1.0e-16, n_ill))

        # Reference: exact Bayesian estimator in BigFloat
        bK = BigFloat.(K_ill); by = BigFloat.(y_ill)
        bSa = Diagonal(BigFloat.(diag(Sₐ_i))); bSe = Diagonal(BigFloat.(diag(Sₑ_i)))
        bM = bK' * (bSe \ bK) + inv(bSa)
        x_ref = Float64.(bM \ (bK' * (bSe \ by)))

        prob = BayesianLinearProblem(K_ill, y_ill, zeros(m_ill), Sₐ_i, Sₑ_i)
        s_qr  = solve(prob, RodgersQR())
        s_nor = solve(prob, RodgersNormal())

        err_qr  = norm(s_qr.x̂  - x_ref) / norm(x_ref)
        err_nor = norm(s_nor.x̂ - x_ref) / norm(x_ref)
        @test cond(K_ill) > 1.0e9
        @test err_qr < err_nor             # QR strictly wins on the numerics
    end

    @testset "solve! reuses workspace (RodgersQR)" begin
        prob = BayesianLinearProblem(K, y, xₐ, Sₐ_diag, Sₑ_diag)
        alg = RodgersQR()
        ws = allocate_workspace(prob, alg)
        sol = InverseSolution(prob)
        solve!(sol, prob, alg, ws)
        a = @allocated solve!(sol, prob, alg, ws)
        @test a < 200_000   # Bounded by qr! + small temporaries
    end
end
