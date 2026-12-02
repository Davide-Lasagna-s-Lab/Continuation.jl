"""
    Continuation

Pseudo-arclength continuation of the solutions of `G(u, p) = 0` in a scalar parameter `p`,
through folds, with matrix-free Newton–GMRES corrections. [`continuation!`](@ref) has a
generic method, for any residual and its derivatives, and a method for periodic and
relative periodic orbits built from Flows.jl propagators with the multiple-shooting
formulation of NKSearch.jl. Options are set with [`COpts`](@ref).
"""
module Continuation

using LinearAlgebra, Parameters, Printf

using GMRES, NKRoots

import Flows, NKSearch
import NKSearch: MVector

export continuation!, COpts, ConstantStepSize, AdaptiveStepSize
export ContinuationDirection, Forward, Backward, Bidirectional
export ArclengthNorm, UnweightedArclength, WeightedArclength
export MVector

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
