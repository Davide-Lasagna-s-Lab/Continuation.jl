module FlowContinuation

using LinearAlgebra, Parameters, Printf

using GMRES

export continuation!, COpts, ConstantStepSize, AdaptiveStepSize

include("cstate.jl")
include("csystem.jl")
include("stepsize.jl")
include("copts.jl")
include("predict.jl")
include("correct.jl")
include("output.jl")
include("continuation.jl")

end
