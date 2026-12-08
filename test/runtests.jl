using Aqua, JET, Test, OptimalEstimationRetrievals

@testset "OptimalEstimationRetrievals.jl" begin
    include("test_linear.jl")
    include("test_rodgers.jl")
    include("test_fixed_gain.jl")
    include("test_tikhonov.jl")
    include("test_reg_selection.jl")
    include("test_diagnostics.jl")
    include("test_jacobian.jl")
    include("test_nonlinear.jl")
    include("test_separable.jl")
    include("test_batch.jl")
    include("test_extensions.jl")
    include("test_allocations.jl")
end

@testset "Aqua/JET quality" begin
    Aqua.test_all(OptimalEstimationRetrievals)
    if get(ENV, "OPTIMAL_ESTIMATION_RUN_JET", "false") == "true"
        JET.test_package(
            OptimalEstimationRetrievals;
            target_modules=(OptimalEstimationRetrievals,),
        )
    end
end
