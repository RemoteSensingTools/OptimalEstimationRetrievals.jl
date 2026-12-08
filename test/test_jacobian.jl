using OptimalEstimationRetrievals, LinearAlgebra, Random, Test
include("test_utils.jl")

@testset "Jacobian methods" begin
    Random.seed!(404)
    t = collect(range(0.0, 5.0; length=40))
    F = ExpDecay(t)
    x = [2.0, 0.3]
    n, m = length(t), length(x)

    # Reference Jacobian computed analytically
    J_ref = Matrix{Float64}(undef, n, m)
    expdecay_jac!(J_ref, x, t)

    # Workspace stub: NonlinearWorkspace inner fields used by jacobian!.
    ws = (jac_scratch=Vector{Float64}(undef, m), Fx_pert=Vector{Float64}(undef, n))

    @testset "AnalyticJacobian" begin
        method = AnalyticJacobian((J, x) -> expdecay_jac!(J, x, t))
        J = similar(J_ref)
        OptimalEstimationRetrievals.jacobian!(J, method, F, x, ws)
        @test J == J_ref
    end

    @testset "FiniteDiffJacobian central differences" begin
        method = FiniteDiffJacobian()
        J = similar(J_ref)
        OptimalEstimationRetrievals.jacobian!(J, method, F, x, ws)
        @test isapprox(J, J_ref; rtol=1.0e-7, atol=1.0e-10)
    end

    @testset "FiniteDiff allocation profile" begin
        method = FiniteDiffJacobian()
        J = similar(J_ref)
        OptimalEstimationRetrievals.jacobian!(J, method, F, x, ws)
        a = @allocated OptimalEstimationRetrievals.jacobian!(J, method, F, x, ws)
        @test a < 256
    end
end
