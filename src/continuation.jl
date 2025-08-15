# TODO: move Newton-GMRES-hookstep solver to separate package to avoid reimplimentation
# TODO: use NKRoots.jl package for correct step
# TODO: add initial check to make sure initial state is actually a solution
# TODO: add adaptive step size algorithm

"""
    The docs.
"""
function continuation!(u::X, prng::NTuple{2, Real}, G, Gu, Gp::X, update!, opts::COpts=COpts()) where {X}
    # form continuation state
    x  = CState(u, prng[1])
    xp = similar(x)
    xs = similar(x); xs_prev = zero(x)
    dx = similar(x)
    b  = similar(x)

    # form augmented linear system
    L = CSystem(x, G, Gu, update!)

    # callback
    opts.callback(x.u, x.p) && return x.u, x.p

    # print header and initial status
    opts.verbose && display_header(opts.io)
    corr_res = 0.0; corr_iters = 0; pred_res = 0.0
    opts.verbose && display_status(opts.io, x.p, x.u, opts.ds, corr_res, corr_iters, pred_res, opts)

    # loop over range of parameter values
    while prng[1] <= x.p <= prng[2]
        # get next step in continuation
        xp .= x
        pred_res, _          = predict!(xp, Gu, Gp, xs, xs_prev, opts)
        corr_res, corr_iters = correct!(x, L, b, xs, xp, dx, opts)
        
        # check if correction iterations maximum
        corr_iters > opts.maxiter && throw(error("Correction step failed to converge!"))

        # print current state
        opts.verbose && display_status(opts.io, x.p, x.u, opts.ds, corr_res, corr_iters, pred_res, opts)

        # callback
        opts.callback(x.u, x.p) && break

        # update previous tangent direction
        xs_prev .= xs
    end

    return x.u, x.p
end
