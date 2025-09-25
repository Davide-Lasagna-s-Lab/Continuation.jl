# Continuation residual calculation with cached data.

struct CResidual{X, T, F}
    xs::CState{X, T}
    xp::CState{X, T}
    G::F
    tmp::CState{X, T}

    CResidual(xs::CState{X, T}, xp::CState{X, T}, G::F) where {X, T, F} = new{X, T, F}(xs, xp, G, zero(xs))
end

# compute rhs residual of newton problem in-place
function (f::CResidual{X, T})(out::CState{X, T}, x::CState{X, T}) where {X, T}
    # aliases
    xs  = f.xs
    xp  = f.xp
    tmp = f.tmp

    # governing equation residual
    out.u .= f.G(x.u, x.p)

    # normality residual
    tmp   .= x .- xp
    out.p  = dot(tmp, xs)

    return out
end
