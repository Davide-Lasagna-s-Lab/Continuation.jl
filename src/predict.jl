# Predictor step for pseudo-arclength continuation

function predict!(xp, Gu, Gp, xs, xs_prev, ds, opts)
    # solve for tangent direction
    Gp .*= -1.0
    _, res, iters = GMRES.gmres!(xs.u, Gu, Gp, rel_rtol=opts.predict_rtol,
                                                maxiter=opts.predict_maxiter,
                                                verbose=opts.predict_verbose)
    Gp .*= -1.0
    xs.p = 1.0

    # normalise
    mag = norm(xs)
    xs.u ./= mag
    xs.p /= mag

    # check if tangent space is in the correct direction
    dot(xs, xs_prev) < 0 && (xs .*= -1.0)

    # compute predicted continuation
    xp .+= ds.*xs

    return res, iters
end
