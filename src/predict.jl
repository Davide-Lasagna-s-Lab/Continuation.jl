# Predictor step for pseudo-arclength continuation

function predict!(L, ds, dir::OneWay, opts)
    # aliases
    x       = L.x
    xs      = L.xs
    xs_prev = L.xs_prev
    xp      = L.xp
    Gu      = L.Gu
    Gp      = L.Gp

    # the tangent solves Gu⋅xs.u = −s⋅Gp with xs.p = s
    s = _sign(dir)
    s > 0 && (Gp .*= -1.0)

    # solve for tangent direction
    _, res, iters = GMRES.gmres!(xs.u, Gu, Gp, rel_rtol=opts.predict_rtol,
                                                maxiter=opts.predict_maxiter,
                                                verbose=opts.predict_verbose)

    # restore Gp and set the parameter component of the tangent
    s > 0 && (Gp .*= -1.0)
    xs.p = s

    # normalise
    mag = norm(xs)
    xs.u ./= mag
    xs.p  /= mag

    # check if tangent space is in the correct direction
    dot(xs, xs_prev) < 0 && (xs .*= -1.0)

    # compute predicted continuation
    xp .= x .+ ds.*xs

    return res, iters
end
