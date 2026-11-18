module Continuation

using LinearAlgebra, Parameters, Printf

using GMRES, NKRoots

import Flows, NKSearch
import NKSearch: MVector

export continuation!, COpts, ConstantStepSize, AdaptiveStepSize
export ContinuationDirection, Forward, Backward, Bidirectional
export ArclengthNorm, UnweightedArclength, WeightedArclength
export MVector, FlowOperators

include("cstate.jl")
include("arclength.jl")
include("csystem.jl")
include("cresidual.jl")
include("stepsize.jl")
include("copts.jl")
include("direction.jl")
include("predict.jl")
include("correct.jl")
include("output.jl")
include("flows/flow_operators.jl")
include("flows/shooting.jl")
include("continuation.jl")

end
