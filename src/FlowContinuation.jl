module FlowContinuation

using LinearAlgebra, Parameters

using GMRES

export COpts

include("cstate.jl")
include("csystem.jl")
include("copts.jl")
include("predict.jl")
include("correct.jl")
include("continuation.jl")

end
