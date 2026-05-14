# Shared fixtures across test files. Each test file is responsible for `using`
# the modules it needs; this file only defines reusable types and helpers.

if !@isdefined(ExpDecay)
    struct ExpDecay{T}
        t::Vector{T}
    end
    (m::ExpDecay)(out, x) = (@. out = x[1] * exp(-x[2] * m.t); out)

    function expdecay_jac!(J, x, t)
        @inbounds for i in eachindex(t)
            e = exp(-x[2] * t[i])
            J[i, 1] = e
            J[i, 2] = -x[1] * t[i] * e
        end
    end
end
