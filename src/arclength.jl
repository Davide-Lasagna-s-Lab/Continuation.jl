# Inner products that define the arclength along a branch.

"""
    ArclengthNorm

The inner product of continuation states `x = (u, p)` that defines the arclength along a
branch: it sets the pseudo-arclength condition, the normalisation of the tangent, and so
the meaning of the step sizes `ds_init`, `ds_min` and `ds_max`, and the turning angle of
a step. See [`UnweightedArclength`](@ref) and [`WeightedArclength`](@ref).
"""
abstract type ArclengthNorm end

"""
    UnweightedArclength()

The arclength of the inner product ⟨x, y⟩ = ⟨u, v⟩ + p q of states `x = (u, p)` and
`y = (v, q)`.
"""
struct UnweightedArclength <: ArclengthNorm end

"""
    WeightedArclength(θ)

The arclength of the inner product ⟨x, y⟩ = θ/n ⟨u, v⟩ + (1 − θ) p q of states
`x = (u, p)` and `y = (v, q)`, where `n = length(u)` and `0 < θ < 1`. The factor `1/n`
makes the contribution of the state independent of its dimension, so that the parameter
keeps a share of each step when `u` is large.
"""
struct WeightedArclength <: ArclengthNorm
    θ::Float64

    function WeightedArclength(θ::Real)
        0 < θ < 1 || throw(ArgumentError("the weight θ must lie in (0, 1), got $θ"))
        return new(θ)
    end
end

_adot(::UnweightedArclength, a::CState, b::CState) = dot(a, b)
_adot(w::WeightedArclength, a::CState, b::CState) =
    w.θ/length(a.u)*dot(a.u, b.u) + (1 - w.θ)*a.p*b.p

_anorm(w::ArclengthNorm, a::CState) = sqrt(_adot(w, a, a))
