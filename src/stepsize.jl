# ~~~ Abstract interface for step size ~~~
"""
    StepMethod

How `continuation!` chooses the arclength step. A subtype `S` implements

- `update_step_size(ds, ::S, iters)`: the step after a point accepted with `iters`
  Newton iterations;
- `reject_step(ds, ::S, reason)`: the step with which to try again after the step `ds`
  was rejected for `reason`, a string, or an error;
- `max_angle(::S)`: the largest angle between the tangent and the secant to the new point
  for which a step is accepted.
"""
abstract type StepMethod end
update_step_size(ds, sm::StepMethod, iters) = error("update method not implemented for $(typeof(sm))")
reject_step(ds, sm::StepMethod, reason) = error("rejection method not implemented for $(typeof(sm))")
max_angle(sm::StepMethod) = error("max_angle not implemented for $(typeof(sm))")


# ~~~ Constant step size ~~~
"""
    ConstantStepSize()

Keep the step at `opts.ds_init`. A step that is rejected, because its correction did not
converge, raises an error. There is no limit on the turning angle.
"""
struct ConstantStepSize <: StepMethod end
update_step_size(ds, ::ConstantStepSize, iters) = ds
reject_step(ds, ::ConstantStepSize, reason) =
    error("step rejected with the constant step size ds = $ds: $reason")
max_angle(::ConstantStepSize) = float(π)


# ~~~ Adaptive step size ~~~
"""
    AdaptiveStepSize(; lower_bound=2, upper_bound=4, growth_factor=1.1,
                       shrink_factor=0.5, max_angle=π/12)

Adapt the step to the number of Newton iterations of each correction: multiply it by
`growth_factor` after fewer than `lower_bound` iterations and by `shrink_factor` after more
than `upper_bound`. A step is rejected, and tried again with `shrink_factor` times the
step, when its correction does not converge or when the angle between the tangent and the
secant to the new point exceeds `max_angle`, which guards against jumping to another
branch. `upper_bound` must be smaller than `opts.correct_maxiter`.
"""
struct AdaptiveStepSize <: StepMethod
      lower_bound::Int
      upper_bound::Int
    growth_factor::Float64
    shrink_factor::Float64
        max_angle::Float64

    function AdaptiveStepSize(; lower_bound::Integer=2,
                                upper_bound::Integer=4,
                              growth_factor::Real=1.1,
                              shrink_factor::Real=0.5,
                                  max_angle::Real=π/12)
        lower_bound <= upper_bound ||
            throw(ArgumentError("lower_bound = $lower_bound must not exceed upper_bound = $upper_bound"))
        growth_factor > 1 ||
            throw(ArgumentError("growth_factor must be greater than 1, got $growth_factor"))
        0 < shrink_factor < 1 ||
            throw(ArgumentError("shrink_factor must lie in (0, 1), got $shrink_factor"))
        0 < max_angle <= π ||
            throw(ArgumentError("max_angle must lie in (0, π], got $max_angle"))
        new(lower_bound, upper_bound, growth_factor, shrink_factor, max_angle)
    end
end
function update_step_size(ds, sm::AdaptiveStepSize, iters)
    iters < sm.lower_bound && (ds *= sm.growth_factor)
    iters > sm.upper_bound && (ds *= sm.shrink_factor)
    return ds
end
reject_step(ds, sm::AdaptiveStepSize, reason) = ds*sm.shrink_factor
max_angle(sm::AdaptiveStepSize) = sm.max_angle

# consistency of the step method with the other options
_check_step_method(::StepMethod, opts) = nothing
function _check_step_method(sm::AdaptiveStepSize, opts)
    sm.upper_bound < opts.correct_maxiter || throw(ArgumentError(
        "AdaptiveStepSize: upper_bound = $(sm.upper_bound) must be smaller than " *
        "correct_maxiter = $(opts.correct_maxiter), or the step is never reduced"))
    return nothing
end
