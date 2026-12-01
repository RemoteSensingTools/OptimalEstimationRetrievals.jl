# Run with CUDA available on LOAD_PATH and a supported device.
using CUDA
CUDA.functional() || error("A working CUDA device is required for this test")
CUDA.allowscalar(false)
include("test_batch.jl")
@testset "CUDA batch separable MAP" begin
    check_batch(CuArray)
    check_batch(CuArray,Float32)
end
