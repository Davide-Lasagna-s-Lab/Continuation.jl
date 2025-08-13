# Augmented vector for primary variables and parameter.

# requires type X to have broadcasting rules, dot product, similar, length, and indexing

# ~~~~~~~~~~~~~~~ #
# Type Definition #
# ~~~~~~~~~~~~~~~ #
mutable struct CState{X, T} <: AbstractVector{T}
    const u::X
          p::T
end


# ~~~~~~~~~~~~~~~ #
# Array Interface #
# ~~~~~~~~~~~~~~~ #
Base.IndexStyle(::Type{<:CState}) = IndexLinear()
Base.similar(x::CState{X, T}, ::Type{S}=T) where {X, T, S} = CState(similar(x.u, T), T(x.p))
@inline Base.size(x::CState) = (length(x.u) + 1,)
function Base.getindex(x::CState, i::Int)
    if 0 < i < length(x)
        return x.u[i]
    elseif i == length(x)
        return x.p
    else
        throw(BoundsError(x, i))
    end
end
function Base.setindex!(x::CState, val, i::Int)
    if 0 < i < length(x)
        return x.u[i] = val
    elseif i == length(x)
        return x.p = val
    else
        throw(BoundsError(x, i))
    end
end

# ~~~~~~~~~~~~~~~ #
#  Broadcasting   #
# ~~~~~~~~~~~~~~~ #
const CStateStyle = Base.Broadcast.ArrayStyle{CState}
Base.BroadcastStyle(::Type{<:CState}) = CStateStyle()

@inline function Base.copyto!(dest::CState, bc::Base.Broadcast.Broadcasted{CStateStyle})
    bcf = Broadcast.flatten(bc)
    Broadcast.broadcast!(bcf.f, dest.u, map(arg->_get_u(arg), bcf.args)...)
    dest.p = Broadcast.broadcast(bcf.f, map(arg->_get_p(arg), bcf.args)...)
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
