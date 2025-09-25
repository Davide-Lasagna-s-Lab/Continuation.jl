# TODO: allow continuation to continue after failing correction
# TODO: different output if hookstep is used
# TODO: add back simple corrector method

"""
    continuation!

Perform pseudo-arclength continuation in a given direction within a given
parameter range starting from a specific solution and parameter value.

# Arguments
- `u::X`: starting solution for the continuation
- `p::Real`: parameter value of the starting solution
- `prng::NTuple{2, Real}`: parameter range to compute the continuation
- `G::Any`: residual function for the solution and parameter, with required
            signature G(u, p)
- `Gu::Any`: gradient of the residual w.r.t. the solution `u`, required
             implemented mul! method
- `Gp::X`: gradient of the residual w.r.t. the parameter `p`
- `update!::Any`: update methods for Gu and Gp for the Newton solution
- `opts::COpts`: continuation options
- `direction::Symbol=:forward`: parameter direction for the continuation

# Interface requirements for `X`
- `dot(::X, ::X)->Real`
- `similar(::X)->X`
- `zero(::X)->X`
- `length(::X)->Int`
- `getindex(::X, ::Int)->eltype(X)`
- `setindex!(::X, val, ::Int)->eltype(X)`
- general vector broadcasting rules
"""
function continuation!(u::X, p::Real, prng::NTuple{2, Real}, G, Gu, Gp::X, update!, opts::COpts=COpts(); direction::Symbol=:forward) where {X}
    # check if initial point is a solution on the branch
    norm(G(u, p)) < opts.res_tol || throw(ArgumentError("Starting point is not a solution"))

    # form continuation state
    x       = CState(u, p)
    xp      = zero(x)
    xs      = zero(x)
    xs_prev = zero(x)

    # extract initial step size from options
    ds = opts.ds_init

    # construct augmented linear system
    F = CResidual(xs, xp, G)
    L = CSystem(x, xs, xs_prev, xp, Gu, Gp, update!)

    # callback
    opts.callback(x.u, x.p) && return x.u, x.p

    # print header and initial status
    opts.verbose && display_header(opts.io)
    corr_res = 0.0; corr_iters = 0; pred_res = 0.0
    opts.verbose && display_status(opts.io, x.p, x.u, ds, corr_res, corr_iters, pred_res, opts)

    # loop over range of parameter values
    while prng[1] <= x.p <= prng[2]
        # continue solution
        pred_res, _                   = predict!(L, ds, direction, opts)
        x .= xp
        _, corr_iters, corr_res, _, _ = nkroot!(F, L, x, _convert_opts(opts))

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
