using Test, OptimalEstimation

@testset "OptimalEstimation.jl" begin
    include("test_linear.jl")
    include("test_rodgers.jl")
    include("test_tikhonov.jl")
    include("test_reg_selection.jl")
    include("test_diagnostics.jl")
    include("test_jacobian.jl")
    include("test_nonlinear.jl")
    include("test_extensions.jl")
    include("test_allocations.jl")
end
