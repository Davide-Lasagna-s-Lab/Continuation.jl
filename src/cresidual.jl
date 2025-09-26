# Continuation residual calculation with cached data.

struct CResidual{X, T, F}
    xs::CState{X, T}
    xp::CState{X, T}
    G::F
    tmp::CState{X, T}

    CResidual(xs::CState{X, T}, xp::CState{X, T}, G::F) where {X, T, F} = new{X, T, F}(xs, xp, G, zero(xs))
end

# compute rhs residual of newton problem in-place
(f::CResidual{X, T})(out::CState{X, T}, x::CState{X, T}) where {X, T} = _compute_residual!(out, x, f.G, f.xs, f.xp, f.tmp)

# compute residual using internal variable
(f::CResidual{X, T})(x::CState{X, T}) where {X, T} = _compute_residual!(f.tmp, x, f.G, f.xs, f.xp, f.tmp)

function _compute_residual!(out, x, G, xs, xp, tmp)
    # normality residual
    tmp   .= x .- xp
    out.p  = dot(tmp, xs)

    # governing equation residual
    out.u .= G(x.u, x.p)

    return out
end
