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
- operators `Gu` and `Gp` should extend the `update!` method for their specific
  types, or `Gu` should extend [`update_linearisation!`](@ref) to update both
"""
function continuation!(u::X, p::Real, prng::NTuple{2, Real}, G, Gu, Gp::X, opts::COpts=COpts(); direction::Symbol=:forward) where {X}
    # form continuation state
    x       = CState(u, p)
    dx      = zero(x)
    xp      = zero(x)
    xs      = zero(x)
    xs_prev = zero(x)

    # extract initial step size from options
    ds = opts.ds_init

    # construct augmented linear system
    F = CResidual(xs, xp, G)
    L = CSystem(x, xs, xs_prev, xp, Gu, Gp)

    # callback
    opts.callback(x.u, x.p) && return x.u, x.p

    # print header and initial status
    opts.verbose && display_header(opts.io)
    corr_res = 0.0; corr_iters = 0; pred_res = 0.0
    opts.verbose && display_status(opts.io, x.p, x.u, ds, corr_res, corr_iters, pred_res, opts)

    # loop over range of parameter values
    it = 1
    while prng[1] <= x.p <= prng[2]
        # continue solution
        pred_res, _          = predict!(L, ds, direction, opts)
        x .= xp
        corr_res, corr_iters = correct!(F, L, x, dx, opts)

        # print current state
        (opts.verbose && it % opts.printevery == 0) && display_status(opts.io, x.p, x.u, ds, corr_res, corr_iters, pred_res, opts)

        # callback
        opts.callback(x.u, x.p) && break

        # check if correction iterations maximum
        corr_iters > opts.correct_maxiter && throw(error("Correction step failed to converge!"))

        # update step size
        ds = update_step_size(ds, opts.step_method, corr_iters)

        # update previous tangent direction
        xs_prev .= xs
        it += 1
    end

    return x.u, x.p
end

"""
    continuation!(u::MVector, p::Real, prng::NTuple{2, Real}, ops::FlowOperators,
                  opts::COpts=COpts(); direction::Symbol=:forward)

Continue the periodic orbit, or relative periodic orbit, `u` at parameter `p` through the
parameter range `prng`, using the flow propagators `ops` (see [`FlowOperators`](@ref)).
The residual, its Jacobian and its parameter derivative are those of the
multiple-shooting problem (see [`shooting_operators`](@ref)), and the continuation is
that of the generic method. `u` is updated in place.
"""
function continuation!(u::MVector, p::Real, prng::NTuple{2, Real}, ops::FlowOperators,
                       opts::COpts=COpts(); direction::Symbol=:forward)
    G, Gu, Gp = shooting_operators(u, p, ops)
    return continuation!(u, Float64(p), prng, G, Gu, Gp, opts; direction)
end
