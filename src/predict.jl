# Predictor step for pseudo-arclength continuation

function predict!(xp, Gu, Gp, xs, xs_prev, ds, direction, opts)
    # check continuation direction
    direction == :forward && Gp .*= -1.0

    # solve for tangent direction
    _, res, iters = GMRES.gmres!(xs.u, Gu, Gp, rel_rtol=opts.predict_rtol,
                                                maxiter=opts.predict_maxiter,
                                                verbose=opts.predict_verbose)

    # update for continuation direction
    direction == :forward  && Gp .*= -1.0
    direction == :forward  && xs.p = 1.0
    direction == :backward && xs.p = -1.0

    # normalise
    mag = norm(xs)
    xs.u ./= mag
    xs.p /= mag

    # check if tangent space is in the correct direction
    # FIXME: this will cause an issue when continuation direction is switched
    dot(xs, xs_prev) < 0 && (xs .*= -1.0)

    # compute predicted continuation
    xp .+= ds.*xs

    return res, iters
end
