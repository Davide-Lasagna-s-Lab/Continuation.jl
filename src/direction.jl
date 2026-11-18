# Directions in which `continuation!` traces a branch.

"""
    ContinuationDirection

The direction in which `continuation!` traces a branch from its starting point:
[`Forward`](@ref), [`Backward`](@ref) or [`Bidirectional`](@ref).
"""
abstract type ContinuationDirection end

"""
    Forward()

Trace the branch in the direction in which the parameter increases at the starting
point. The orientation of the branch is kept beyond that, so the parameter decreases
after a fold.
"""
struct Forward <: ContinuationDirection end

"""
    Backward()

Trace the branch in the direction in which the parameter decreases at the starting
point. The orientation of the branch is kept beyond that, so the parameter increases
after a fold.
"""
struct Backward <: ContinuationDirection end

"""
    Bidirectional()

Trace the branch [`Forward`](@ref) from the starting point and then [`Backward`](@ref)
from the same point.
"""
struct Bidirectional <: ContinuationDirection end

const OneWay = Union{Forward, Backward}

# sign of the parameter component of the first tangent
_sign(::Forward)  =  1.0
_sign(::Backward) = -1.0

_check_direction(d::ContinuationDirection) = d
function _check_direction(s::Symbol)
    hint = s === :forward  ? "; use Forward()"  :
           s === :backward ? "; use Backward()" : ""
    throw(ArgumentError("direction must be Forward(), Backward() or Bidirectional(), not :$s$hint"))
end
_check_direction(d) =
    throw(ArgumentError("direction must be a ContinuationDirection, got $(repr(d))"))

# the callback is given the direction when it has a method that accepts it
_callback(cb, u, p, dir) = applicable(cb, u, p, dir) ? cb(u, p, dir) : cb(u, p)
