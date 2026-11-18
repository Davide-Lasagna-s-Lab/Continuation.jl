"""
    continuation!

Perform pseudo-arclength continuation in a given direction within a given
parameter range starting from a specific solution and parameter value.

# Arguments
- `u::X`: starting solution for the continuation, updated in place
- `p::Real`: parameter value of the starting solution
- `prng::NTuple{2, Real}`: parameter range to compute the continuation
- `G::Any`: residual function for the solution and parameter, with required
            signature G(u, p)
- `Gu::Any`: gradient of the residual w.r.t. the solution `u`, required
             implemented mul! method
- `Gp::X`: gradient of the residual w.r.t. the parameter `p`
- `opts::COpts`: continuation options
- `direction::ContinuationDirection=Forward()`: [`Forward()`](@ref Forward),
  [`Backward()`](@ref Backward) or [`Bidirectional()`](@ref Bidirectional)

A branch ends when the parameter leaves `prng` or the callback returns `true`. The
callback `opts.callback` is called at the starting point and at every point found along
the branch, as `callback(u, p, dir)` if it has a method for three arguments, where `dir` is
`Forward()` or `Backward()`, and as `callback(u, p)` otherwise. With `Bidirectional()` the
starting point is reported once, and a callback that returns `true` ends only the branch
on which it was called.

# Returns
- `(u, p)`, the last point of the branch, for `Forward()` and `Backward()`
- `(forward = (u, p), backward = (u, p))`, the last points of both branches, for
  `Bidirectional()`; `u` then holds the last point of the backward branch

# Interface requirements for `X`
- `dot(::X, ::X)->Real`
- `similar(::X)->X`
- `zero(::X)->X`
- `copy(::X)->X`
- `length(::X)->Int`
- `getindex(::X, ::Int)->eltype(X)`
- `setindex!(::X, val, ::Int)->eltype(X)`
- general vector broadcasting rules
- operators `Gu` and `Gp` should extend the `update!` method for their specific
  types, or `Gu` should extend [`update_linearisation!`](@ref) to update both
"""
function continuation!(u::X, p::Real, prng::NTuple{2, Real}, G, Gu, Gp::X, opts::COpts=COpts();
                       direction=Forward()) where {X}
    dir = _check_direction(direction)

    # form continuation state
    x       = CState(u, p)
    dx      = zero(x)
    xp      = zero(x)
    xs      = zero(x)
    xs_prev = zero(x)

    # construct augmented linear system
    F = CResidual(xs, xp, G)
    L = CSystem(x, xs, xs_prev, xp, Gu, Gp)

    return _run!(dir, F, L, x, dx, prng, opts)
end

_run!(dir::OneWay, F, L, x, dx, prng, opts) =
    (_branch!(F, L, x, dx, prng, dir, opts, true); (x.u, x.p))

function _run!(::Bidirectional, F, L, x, dx, prng, opts)
    u0, p0 = copy(x.u), x.p

    _branch!(F, L, x, dx, prng, Forward(), opts, true)
    fwd = (copy(x.u), x.p)

    # restart from the starting point with no previous tangent, so that the direction
    # of the first tangent is that of `Backward()`
    x.u .= u0
    x.p  = p0
    L.xs      .= zero.(L.xs)
    L.xs_prev .= zero.(L.xs_prev)
    update!(L)

    _branch!(F, L, x, dx, prng, Backward(), opts, false)
    return (forward = fwd, backward = (x.u, x.p))
end

# Trace one branch from `x`, which is updated in place, until the parameter leaves `prng`
# or the callback returns `true`. `report_start` sets whether the starting point is
# passed to the callback.
function _branch!(F, L, x, dx, prng, dir::OneWay, opts, report_start::Bool)
    ds = opts.ds_init
    xs, xs_prev = L.xs, L.xs_prev

    # callback
    report_start && _callback(opts.callback, x.u, x.p, dir) && return x

    # print header and initial status
    if opts.verbose
        display_direction(opts.io, dir)
        display_header(opts.io)
        display_status(opts.io, x.p, x.u, ds, 0.0, 0, 0.0, opts)
    end

    # loop over range of parameter values
    it = 1
    while prng[1] <= x.p <= prng[2]
        # continue solution
        pred_res, _          = predict!(L, ds, dir, opts)
        x .= L.xp
        corr_res, corr_iters = correct!(F, L, x, dx, opts)

        # print current state
        (opts.verbose && it % opts.printevery == 0) && display_status(opts.io, x.p, x.u, ds, corr_res, corr_iters, pred_res, opts)

        # callback
        _callback(opts.callback, x.u, x.p, dir) && break

        # check if correction iterations maximum
        corr_iters > opts.correct_maxiter && throw(error("Correction step failed to converge!"))

        # update step size
        ds = update_step_size(ds, opts.step_method, corr_iters)

        # update previous tangent direction
        xs_prev .= xs
        it += 1
    end

    return x
end

"""
    continuation!(u::MVector, p::Real, prng::NTuple{2, Real}, ops::FlowOperators,
                  opts::COpts=COpts(); direction=Forward())

Continue the periodic orbit, or relative periodic orbit, `u` at parameter `p` through the
parameter range `prng`, using the flow propagators `ops` (see [`FlowOperators`](@ref)).
The residual, its Jacobian and its parameter derivative are those of the
multiple-shooting problem (see [`shooting_operators`](@ref)), and the continuation is
that of the generic method. `u` is updated in place.
"""
function continuation!(u::MVector, p::Real, prng::NTuple{2, Real}, ops::FlowOperators,
                       opts::COpts=COpts(); direction=Forward())
    G, Gu, Gp = shooting_operators(u, p, ops)
    return continuation!(u, Float64(p), prng, G, Gu, Gp, opts; direction)
end
