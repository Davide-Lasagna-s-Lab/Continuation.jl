module FlowContinuation

using LinearAlgebra, Parameters, Printf

using GMRES

export continuation!, COpts

include("cstate.jl")
include("csystem.jl")
include("copts.jl")
include("predict.jl")
include("correct.jl")
include("output.jl")
include("continuation.jl")

end
