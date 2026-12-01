using Test

using LinearAlgebra

using Continuation

import Flows


# residual function
G(x::Vector{Float64}, r::Float64) = r + x[1]^2

# linearised state operator
struct Gx
    x::Vector{Float64}
end

Base.:*(L::Gx, δx::Vector{Float64}) = mul!(similar(δx), L, δx)
function LinearAlgebra.mul!(out::Vector{Float64},
                              L::Gx,
                             δx::Vector{Float64})
    out[1] = 2*L.x[1]*δx[1]
    return out
end

# update methods for linear operators
function Continuation.update!(L::Gx, x::Vector{Float64}, ::Float64)
    L.x[1] = x[1]
    return L
end

function Continuation.update!(Gr::Vector{Float64}, ::Vector{Float64}, ::Float64)
    Gr[1] = 1.0
    return Gr
end

# what `f()` prints to stdout
capture_stdout(f) = mktemp() do path, io
    redirect_stdout(f, io)
    flush(io)
    read(path, String)
end

include("test_cstate.jl")
include("test_csystem.jl")
include("test_cresidual.jl")
include("test_stepsize.jl")
include("test_predict.jl")
include("test_correct.jl")
include("test_continuation.jl")
include("test_flows.jl")
