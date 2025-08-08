# Augmented vector for primary variables and parameter.

# requires type X to have broadcasting rules, dot product, similar

# ~~~~~~~~~~~~~~~ #
# Type Definition #
# ~~~~~~~~~~~~~~~ #
mutable struct CState{X, T}
    const u::X
          p::T
end


# ~~~~~~~~~~~~~~~ #
# Array Interface #
# ~~~~~~~~~~~~~~~ #
Base.similar(x::CState{X, T}, ::Type{T}) where {X, T} = CState(similar(x.u, T), T(x.p))


# ~~~~~~~~~~~~~~~ #
#  Broadcasting   #
# ~~~~~~~~~~~~~~~ #
const CStateStyle = Base.Broadcast.Style{CState}
Base.BroadcastStyle(::Type{<:CState}) = CStateStyle()

@inline function Base.copyto!(dest::CState, bc::Base.Broadcast.Broadcasted{CStateStyle})
    bcf = Broadcast.flatten(bc)
    Broadcast.broadcast!(bcf.f, dest.u, map.(arg->_get_u(arg), bcf.args)...)
    dest.p = Broadcast.broadcast(bcf.f, map(_get_p(arg), bcf.args)...)
    return dest
end

_get_u(x::CState) = x.u
_get_u(x)         = x
_get_p(x::CState) = x.p
_get_p(x)         = x


# ~~~~~~~~~~~~~~~ #
# Linear Algebra  #
# ~~~~~~~~~~~~~~~ #
LinearAlgebra.dot(x::C, y::C) where {C<:CState} = dot(x.u, y.u) + x.p*y.p
LinearAlgebra.norm(x::CState) = sqrt(dot(x, x))
