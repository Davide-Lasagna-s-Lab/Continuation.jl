# Continuation residual calculation with cached data.

struct CResidual{X, T, F, A<:ArclengthNorm}
    xs::CState{X, T}
    xp::CState{X, T}
    G::F
    tmp::CState{X, T}
    arclength::A

    CResidual(xs::CState{X, T}, xp::CState{X, T}, G::F,
              arclength::A=UnweightedArclength()) where {X, T, F, A<:ArclengthNorm} =
        new{X, T, F, A}(xs, xp, G, zero(xs), arclength)
end

# compute rhs residual of newton problem in-place
(f::CResidual{X, T})(out::CState{X, T}, x::CState{X, T}) where {X, T} = _compute_residual!(out, x, f.G, f.xs, f.xp, f.tmp, f.arclength)

# compute residual using internal variable
(f::CResidual{X, T})(x::CState{X, T}) where {X, T} = _compute_residual!(f.tmp, x, f.G, f.xs, f.xp, f.tmp, f.arclength)

function _compute_residual!(out, x, G, xs, xp, tmp, arclength)
    # normality residual
    tmp   .= x .- xp
    out.p  = _adot(arclength, tmp, xs)

    # governing equation residual
    out.u .= G(x.u, x.p)

    return out
end
