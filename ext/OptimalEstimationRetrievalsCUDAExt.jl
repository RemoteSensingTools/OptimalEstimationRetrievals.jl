module OptimalEstimationRetrievalsCUDAExt

using CUDA
import OptimalEstimationRetrievals: _batch_each!, _batch_matching_backend

_batch_matching_backend(::CuArray, ::CuArray) = true

function batch_kernel(f, count, args)
    b = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if b <= count
        f(b, args...)
    end
    return
end

function _batch_each!(f, reference::CuArray, args...)
    count = size(reference, 2)
    threads = min(128, count)
    @cuda threads=threads blocks=cld(count, threads) batch_kernel(f, count, args)
    return nothing
end

end
