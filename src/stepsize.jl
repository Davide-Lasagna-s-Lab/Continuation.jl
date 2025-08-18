# ~~~ Abstract interface for step size ~~~
abstract type StepMethod end
update_step_size(ds, ::StepMethod, iters) = throw(error("update method not implemented for $(typeof(sm))"))


# ~~~ Constant step size ~~~
struct ConstantStepSize <: StepMethod end
update_step_size(ds, ::ConstantStepSize, iters) = ds


# ~~~ Adaptive step size ~~~
struct AdaptiveStepSize <: StepMethod
      lower_bound::Int
      upper_bound::Int
    growth_factor::Float64
    shrink_factor::Float64

    AdaptiveStepSize(;lower_bound=3,
                      upper_bound=8,
                    growth_factor=1.1,
                    shrink_factor=0.5) = new(lower_bound,
                                             upper_bound,
                                             growth_factor,
                                             shrink_factor)
end
function update_step_size(ds, sm::AdaptiveStepSize, iters)
    iters < sm.lower_bound && (ds *= sm.growth_factor)
    iters > sm.upper_bound && (ds *= sm.shrink_factor)
    return ds
end
