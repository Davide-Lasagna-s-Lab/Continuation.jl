# Predictor step for pseudo-arclength continuation

function predict!(L, ds, direction, opts)
    # aliases
    x       = L.x
    xs      = L.xs
    xs_prev = L.xs_prev
    xp      = L.xp
    Gu      = L.Gu
    Gp      = L.Gp

    # check continuation direction
    direction === :forward && (Gp .*= -1.0)

    # solve for tangent direction
    _, res, iters = GMRES.gmres!(xs.u, Gu, Gp, rel_rtol=opts.predict_rtol,
                                                maxiter=opts.predict_maxiter,
                                                verbose=opts.predict_verbose)

    # update for continuation direction
    direction === :forward  && (Gp   .*= -1.0)
    direction === :forward  && (xs.p   =  1.0)
    direction === :backward && (xs.p   = -1.0)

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
