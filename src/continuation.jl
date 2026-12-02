# TODO: implement higher-order prediction using arc-derivative methods
# TODO: bifurcation detection/identification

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
- `opts::COpts`: continuation options, see [`COpts`](@ref)
- `direction::ContinuationDirection=Forward()`: [`Forward()`](@ref Forward),
  [`Backward()`](@ref Backward) or [`Bidirectional()`](@ref Bidirectional)

The starting point is not corrected: `(u, p)` must already satisfy `G(u, p) = 0` to the
accuracy wanted along the branch.

A branch ends when the parameter leaves `prng` or the callback returns `true`. The
callback `opts.callback` is called at the starting point and at every point found along
the branch, as `callback(u, p, dir)` if it has a method for three arguments, where `dir` is
`Forward()` or `Backward()`, and as `callback(u, p)` otherwise. With `Bidirectional()` the
starting point is reported once, and a callback that returns `true` ends only the branch
on which it was called.

Each step predicts along the tangent to the branch, from a bordered system that is
non-singular at folds, and corrects onto the branch with Newton's method. A point is
accepted when the norm of its residual is below `opts.res_tol` and the angle between the
tangent and the secant to it does not exceed `max_angle` of `opts.step_method`. Otherwise
the step is tried again from the last point with the step given by the step method: an
[`AdaptiveStepSize`](@ref) shrinks it, down to `opts.ds_min`, below which an error is
raised, and a [`ConstantStepSize`](@ref) raises an error at once. Only accepted points
are passed to the callback. A branch also ends after `opts.max_steps` points.

`opts.verbosity` sets what is printed to stdout, each level adding to the one below:
0 nothing; 1 the direction, a status line for every `opts.printevery`-th step, and each
rejected step; 2 the status line of every step and the residual at each Newton iteration
of the correction (the NKRoots table with `opts.use_nkroots`); 3 the GMRES iterations of
the correction and of the prediction.

A step that leaves `prng` is corrected onto the boundary it crossed, with the parameter
fixed at the boundary value, and that point ends the branch. If that correction does not
converge, for example at a fold on the boundary, the branch ends at its last point inside
`prng` with a warning. Arclengths, and so the step sizes, are measured in the inner
product `opts.arclength` (see [`ArclengthNorm`](@ref)).

# Returns
- `(u, p)`, the last point of the branch, on the boundary of `prng` if the branch left
  it, for `Forward()` and `Backward()`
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

# Interface requirements for `Gu` and `Gp`
- `mul!(out::X, Gu, δu::X)` overwrites `out` with the Jacobian of `G` at the current point
  applied to `δu`.
- the linearisation follows the branch through
  [`Continuation.update_linearisation!(Gu, Gp, u, p)`](@ref Continuation.update_linearisation!),
  whose default calls `Continuation.update!(Gu, u, p)` and `Continuation.update!(Gp, u, p)`.
  Either extend `Continuation.update!` for the types of `Gu` and `Gp`, or extend
  `Continuation.update_linearisation!` for the type of `Gu` to update both at once.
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
    F = CResidual(xs, xp, G, opts.arclength)
    L = CSystem(x, xs, xs_prev, xp, Gu, Gp, opts.arclength)

    prng[1] <= p <= prng[2] ||
        throw(ArgumentError("the starting parameter p = $p lies outside the range $prng"))
    _check_step_method(opts.step_method, opts)
    0 <= opts.verbosity <= 3 ||
        throw(ArgumentError("verbosity must be 0, 1, 2 or 3, got $(opts.verbosity)"))
    0 < opts.ds_min <= opts.ds_init <= opts.ds_max || throw(ArgumentError(
        "the step sizes must satisfy 0 < ds_min <= ds_init <= ds_max, got " *
        "ds_min = $(opts.ds_min), ds_init = $(opts.ds_init), ds_max = $(opts.ds_max)"))

    # workspace: the last accepted point and the right-hand side of the tangent solve
    ws = (last = zero(x), rhs = zero(x))

    return _run!(dir, F, L, x, dx, ws, prng, opts)
end

_run!(dir::OneWay, F, L, x, dx, ws, prng, opts) =
    (_branch!(F, L, x, dx, ws, prng, dir, opts, true); (x.u, x.p))

function _run!(::Bidirectional, F, L, x, dx, ws, prng, opts)
    u0, p0 = copy(x.u), x.p

    _branch!(F, L, x, dx, ws, prng, Forward(), opts, true)
    fwd = (copy(x.u), x.p)

    # restart from the starting point
    x.u .= u0
    x.p  = p0
    update!(L)

    _branch!(F, L, x, dx, ws, prng, Backward(), opts, false)
    return (forward = fwd, backward = (x.u, x.p))
end

# Trace one branch from `x`, which is updated in place and must be linearised about by
# `L`, until the parameter leaves `prng`, the callback returns `true` or `opts.max_steps`
# points have been found. `report_start` sets whether the starting point is passed to the
# callback. A step whose correction does not converge, or that turns by more than
# `max_angle(opts.step_method)`, is rejected and tried again from the last point with the
# step given by `reject_step`. A step that leaves `prng` is corrected onto the boundary it
# crossed, with the parameter fixed there, and that point ends the branch; if that
# correction fails, the branch ends at the last point inside `prng` with a warning.
function _branch!(F, L, x, dx, ws, prng, dir::OneWay, opts, report_start::Bool)
    sm = opts.step_method
    ds = opts.ds_init
    xs, xs_prev, last = L.xs, L.xs_prev, ws.last

    # the border of the first tangent solve sets the direction
    xs.u .= zero.(xs.u)
    xs.p  = _sign(dir)
    xs_prev .= xs
    last    .= x

    # callback
    report_start && _callback(opts.callback, x.u, x.p, dir) && return x

    # print header and initial status
    if opts.verbosity >= 1
        display_direction(dir)
        display_header()
        display_status(x.p, x.u, ds, 0.0, 0, 0.0, 0, opts)
    end

    steps = 0
    while prng[1] <= x.p <= prng[2]
        if steps >= opts.max_steps
            opts.verbosity >= 1 && display_max_steps(opts.max_steps)
            break
        end

        # predict along the tangent and correct onto the branch
        pred_res, pred_iters = predict!(L, ws.rhs, ds, opts)
        x .= L.xp
        corr_res, corr_iters, converged = correct!(F, L, x, dx, opts)

        # reject a step that did not converge or that turned too far
        reason = nothing
        if !converged
            reason = @sprintf("correction did not converge, ‖r‖ = %.3e after %d iterations",
                              corr_res, corr_iters)
        else
            θ = _turning_angle(opts.arclength, dx, x, last, xs)
            θ > max_angle(sm) &&
                (reason = @sprintf("turning angle %.3g exceeds %.3g", θ, max_angle(sm)))
        end
        if reason !== nothing
            opts.verbosity >= 1 && display_rejection(last.p, ds, reason)
            ds = reject_step(ds, sm, "$reason, at p = $(last.p)")
            ds < opts.ds_min && error("step size $ds is below ds_min = $(opts.ds_min) " *
                                      "at p = $(last.p): $reason")
            # predict again from the last point, with its tangent as border
            x  .= last
            xs .= xs_prev
            update!(L)
            continue
        end

        # a step that leaves the range is corrected onto the boundary it crossed
        on_boundary = !(prng[1] <= x.p <= prng[2])
        if on_boundary
            pb = clamp(x.p, prng[1], prng[2])
            corr_res, corr_iters, converged = _correct_onto_boundary!(F, L, x, dx, pb, opts)
            if !converged
                @warn "the correction onto the boundary p = $pb of the range did not " *
                      "converge, ‖r‖ = $corr_res after $corr_iters iterations; the branch " *
                      "ends at the last point inside the range, p = $(last.p)"
                x .= last
                break
            end
        end

        steps += 1

        # print current state
        # every step from verbosity 2, so that the correction output above it is attributed
        (opts.verbosity >= 2 || (opts.verbosity == 1 && steps % opts.printevery == 0)) &&
            display_status(x.p, x.u, ds, corr_res, corr_iters, pred_res, pred_iters, opts)

        # callback
        _callback(opts.callback, x.u, x.p, dir) && break
        on_boundary && break

        # accept the point
        xs_prev .= xs
        last    .= x
        ds = clamp(update_step_size(ds, sm, corr_iters), opts.ds_min, opts.ds_max)
    end

    return x
end

# angle, in the arclength inner product, between the tangent `xs` and the secant from `last`
# to `x`, using `tmp` as workspace
function _turning_angle(arclength, tmp, x, last, xs)
    tmp .= x .- last
    n = _anorm(arclength, tmp)
    n > 0 || return float(π)
    return acos(clamp(_adot(arclength, tmp, xs)/(n*_anorm(arclength, xs)), -1.0, 1.0))
end

# Correct `x` onto the branch with the parameter fixed at `pb`, starting from `x` with its
# parameter set to `pb`. The border (0, 1) of the pseudo-arclength system turns its
# normality condition into p = pb. Overwrites the tangent `L.xs` and the prediction
# `L.xp`, so it ends a branch.
function _correct_onto_boundary!(F, L, x, dx, pb, opts)
    xs, xp = L.xs, L.xp
    xs.u .= zero.(xs.u)
    xs.p  = 1
    x.p   = pb
    xp   .= x
    return correct!(F, L, x, dx, opts)
end

"""
    continuation!(u::MVector, p::Real, prng::NTuple{2, Real}, G::Flows.Flow, L::Flows.Flow, F,
                  opts::COpts=COpts(); direction=Forward(), S=nothing, dS=nothing, Lp=nothing,
                  δp=1e-6, ϵT=1e-6, fd_order=2, row_order=:ashtari)

Continue the periodic orbit, or relative periodic orbit, `u` at parameter `p` through the
parameter range `prng`, from the flow propagators of the dynamical system. The residual, its
Jacobian and its parameter derivative are those of the multiple-shooting problem, and the
continuation is that of the generic method. `u` is updated in place.

The parameter of each copy of the propagators is set with `Flows.set_param!`, which calls
`Flows.set_param!(term, p)` on every term of the flow. Define that method for the types of the
terms of your equations; see the documentation of `Flows.set_param!`.

# Arguments
- `G`: nonlinear flow. `G(x, (0, t))` advances `x` in place by `t`.
- `L`: linearised flow. `L(Flows.couple(x, y), (0, t))` advances the base state `x` and
  the perturbation `y` in place.
- `F`: right-hand side of the governing equations. `F(out, x)` overwrites `out` with the
  time derivative at `x` and returns `out`. It fixes the temporal phase of the orbit through
  the condition ⟨f(x₁), δx₁⟩ = 0, so it need not follow changes of the parameter.

# Keyword arguments
- `direction`, as for the generic method.
- `S`, `dS`: spatial shift `S(x, s)`, which shifts `x` by `s` in place, and its generator
  `dS(out, x)`, which overwrites and returns `out` with the derivative of `S(x, s)` with
  respect to `s` at `s = 0`. Pass both for a relative periodic orbit and neither for a
  periodic orbit.
- `Lp`: linearised flow forced by the derivative of the right-hand side with respect to
  the parameter, called as `L`. Started from a zero perturbation, it gives the exact
  derivative of the flow with respect to the parameter. Without it, that derivative is
  a forward finite difference with step `δp`.
- `δp`: step of the finite difference in the parameter.
- `ϵT`, `fd_order`: time step and order (`1`, forward, or `2`, centred) of the finite
  difference that gives the derivative of the end point of a segment with respect to its
  duration.
- `row_order`: arrangement of the rows of the shooting residual and Jacobian, `:ashtari`
  or `:regular`, as in NKSearch.jl.

The residual and Jacobian are those of `NKSearch.IterSolCache`, with the sign of the
residual reversed to match the generic method. The dynamics must be autonomous: every
segment is integrated from time zero.
"""
function continuation!(u::MVector, p::Real, prng::NTuple{2, Real}, G::Flows.Flow, L::Flows.Flow, F,
                       opts::COpts=COpts(); direction=Forward(), S=nothing, dS=nothing,
                       Lp=nothing, δp::Real=1e-6, ϵT::Real=1e-6, fd_order::Integer=2,
                       row_order::Symbol=:ashtari)
    ops = FlowOperators(G, L, F; S, dS, Lp, δp, ϵT, fd_order, row_order)
    R, Ru, Rp = shooting_operators(u, p, ops)
    return continuation!(u, Float64(p), prng, R, Ru, Rp, opts; direction)
end

# Propagators `G` and `L` with an `F` of the type of `u` match both the generic method, which
# takes the parameter derivative of the residual in that place, and the flow method, which takes
# the right-hand side of the equations there.
continuation!(u::X, p::Real, prng::NTuple{2, Real}, G::Flows.Flow, L::Flows.Flow, F::X,
              opts::COpts=COpts(); kwargs...) where {X<:MVector} =
    throw(ArgumentError("continuation! was given the flow propagators G and L with an F of the " *
                        "type of the state u: F must be the right-hand side of the equations, " *
                        "called as F(out, x)"))
