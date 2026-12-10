module OptimalEstimationRetrievalsCUDAExt

using CUDA
import OptimalEstimationRetrievals: _batch_each!, _batch_factor!, _batch_matching_backend,
                                    _batch_project_trial!

_batch_matching_backend(::CuArray, ::CuArray) = true

function batch_kernel(f, count, args)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if b <= count
        f(b, args...)
    end
    return
end

batch_threads(f, reference, count) = min(128, count)

# One thread factors one sounding. Spread these longer jobs across the SMs
# before filling a block. This preserves the QR operation order within a fit.
function batch_threads(::Union{typeof(_batch_factor!),typeof(_batch_project_trial!)}, reference, count)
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
