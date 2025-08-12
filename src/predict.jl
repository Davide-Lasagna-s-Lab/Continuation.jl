# Predictor step for pseudo-arclength continuation

function predict!(xp::C, Gu, Gp::X, xs::C, opts) where {X, C<:CState{X}}
    # solve for tangent direction
    Gp .*= -1.0
    GMRES.gmres!(xs.u, Gu, Gp, rel_rtol=opts.predict_rtol,
                                maxiter=opts.predict_maxiter,
                                verbose=opts.predict_verbose)
    Gp .*= -1.0
    xs.p = 1.0

    # normalise
    mag = norm(xs)
    xs.u ./= mag
    xs.p /= mag

    # compute predicted continuation
    xp .+= opts.ds.*xs

    return xp
end
