# TODO: use NKRoots.jl package for correct step
# TODO: add docs

"""
    The docs.
"""
function continuation!(u::X, p::T, prng::NTuple{2, Real}, G, Gu, Gp, update!, opts::COpts=COpts(); direction::Symbol=:forward) where {X, T<:AbstractFloat}
    # check if initial point is a solution on the branch
    norm(G(u, p)) < opts.res_tol || throw(ArgumentError("Starting point is not a solution"))

    # form continuation state
    x       = CState(u, p)
    xp      = zero(x)
    xs      = zero(x)
    xs_prev = zero(x)
    dx      = zero(x)
    b       = zero(x)

    # update operators before starting
    update!(Gu, x.u, x.p)
    update!(Gp, x.u, x.p)

    # extract initial step size from options
    ds = opts.ds_init

    # form augmented linear system
    L = CSystem(x, G, Gu, update!)

    # callback
    opts.callback(x.u, x.p) && return x.u, x.p

    # print header and initial status
    opts.verbose && display_header(opts.io)
    corr_res = 0.0; corr_iters = 0; pred_res = 0.0
    opts.verbose && display_status(opts.io, x.p, x.u, ds, corr_res, corr_iters, pred_res, opts)

    # loop over range of parameter values
    while prng[1] <= x.p <= prng[2]
        # get next step in continuation
        xp .= x
        pred_res, _          = predict!(xp, Gu, Gp, xs, xs_prev, ds, direction, opts);
        corr_res, corr_iters = correct!(x, L, b, xs, xp, dx, opts)

        # print current state
        opts.verbose && display_status(opts.io, x.p, x.u, ds, corr_res, corr_iters, pred_res, opts)

        # callback
        opts.callback(x.u, x.p) && break

        # check if correction iterations maximum
        corr_iters > opts.maxiter && throw(error("Correction step failed to converge!"))

        # update step size
        ds = update_step_size(ds, opts.step_method, corr_iters)

        # update previous tangent direction
        xs_prev .= xs
    end

    return x.u, x.p
end
