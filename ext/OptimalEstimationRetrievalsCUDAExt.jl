module OptimalEstimationRetrievalsCUDAExt

using CUDA
import OptimalEstimationRetrievals: BatchActive, _batch_each!, _batch_factor!, _batch_matching_backend,
                                    _batch_project!, _batch_projection!

_batch_matching_backend(::CuArray, ::CuArray) = true

function batch_kernel(f, count, args)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if b <= count
        f(b, args...)
    end
    return
end

# Each trial fits the linear coefficients at the proposed nonlinear state.
# Settled soundings keep their accepted spectrum and need no further trial.
function project_trial!(b, status, accepted, factor, projection)
    @inbounds if status[b] === BatchActive && !accepted[b]
        _batch_factor!(b, factor...)
        _batch_project!(b, projection...)
    end
    return nothing
end

function _batch_projection!(y::CuArray, factor, projection, trial::NamedTuple{(:status, :accepted)})
    _batch_each!(project_trial!, y, trial.status, trial.accepted, factor, projection)
end

batch_threads(f, reference, count) = min(128, count)

# One thread factors one sounding. Spread these longer jobs across the SMs
# before filling a block. This preserves the QR operation order within a fit.
function batch_threads(::Union{typeof(_batch_factor!),typeof(project_trial!)}, reference, count)
    multiprocessors = CUDA.attribute(CUDA.device(reference), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    return clamp(count ÷ multiprocessors, 1, 128)
end

function _batch_each!(f, reference::CuArray, args...)
    count = size(reference, 2)
    threads = batch_threads(f, reference, count)
    @cuda threads=threads blocks=cld(count, threads) batch_kernel(f, count, args)
    return nothing
end

end
