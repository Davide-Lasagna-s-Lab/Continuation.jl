# Predictor step for pseudo-arclength continuation

function predict!(xp::C, Gu, Gp::C, xs::C, ds, opts) where {C<:CState}
    # solve for tangent direction
    GMRES.gmres!(xs.u, Gu, Gp, rel_rtol=opts.predict_rtol,
                               maxiter=opts.predict_maxiter,
                               verbose=opts.predict_verbose)
    xs.p = 1.0

    # normalise
    mag = norm(xs)
    xs.u ./= mag
    xs.p /= mag

    # compute predicted continuation
    xp .+= ds.*xs

    return xp
end
