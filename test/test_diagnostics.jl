using OptimalEstimationRetrievals, LinearAlgebra, Random, Test

@testset "Diagnostics" begin
    Random.seed!(99)
    n, m = 100, 6
    K = randn(n, m)
    xₐ = zeros(m)
    Sₐ = Diagonal(fill(2.0, m))
    σ_y = 0.05
    Sₑ = Diagonal(fill(σ_y^2, n))
    xtrue = randn(m)
    y = K * xtrue .+ σ_y .* randn(n)
    prob = BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)
    sol = solve(prob, RodgersQR())

    @testset "Helpers return matching fields" begin
        @test averaging_kernel(sol) === sol.A
        @test gain_matrix(sol)       === sol.G
        @test degrees_of_freedom(sol) == sol.dof
        @test information_content(sol) == sol.info_content
    end

    @testset "tr(A) ≈ dof" begin
        @test isapprox(degrees_of_freedom(sol), tr(sol.A); rtol=1.0e-10)
        @test measurement_degrees_of_freedom(sol) ≈ n - tr(sol.A)
        weighted_residual = sum(abs2, sol.r ./ σ_y)
        @test sol.χ² ≈ weighted_residual / (n - tr(sol.A))
    end

    @testset "Ŝ is symmetric positive-definite" begin
        @test issymmetric(sol.Ŝ)
        @test all(>(0), eigvals(Symmetric(Matrix(sol.Ŝ))))
    end

    @testset "posterior_std consistent with Ŝ" begin
        ps = posterior_std(sol)
        @test all(>(0), ps)
        @test isapprox(ps, sqrt.(diag(sol.Ŝ)); rtol=1.0e-10)
    end

    @testset "DOFs bounded by min(n, m)" begin
        @test 0 ≤ degrees_of_freedom(sol) ≤ min(n, m) + 1.0e-10
    end

    @testset "Information content non-negative" begin
        @test information_content(sol) ≥ -1.0e-10
    end

    @testset "Base.show pretty-print" begin
        io = IOBuffer()
        show(io, MIME"text/plain"(), sol)
        s = String(take!(io))
        @test occursin("InverseSolution", s)
        @test occursin("converged", s)
        @test occursin("χ²", s)
        @test occursin("degrees of freedom", s)
    end

    @testset "Gain matrix G = Ŝ Kᵀ Sₑ⁻¹" begin
        G_ref = Matrix(sol.Ŝ) * K' * inv(Matrix(Sₑ))
        @test isapprox(sol.G, G_ref; rtol=1.0e-8)
    end
end
