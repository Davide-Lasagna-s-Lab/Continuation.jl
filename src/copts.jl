# Options for continuation computation.

"""
    COpts(; kwargs...)

Options of [`continuation!`](@ref), set by keyword; every option has a default.

# Branch
- `callback = (u, p) -> false`: called at the starting point and at every accepted point,
  as `callback(u, p, dir)` if it has a method for three arguments, where `dir` is
  `Forward()` or `Backward()`, and as `callback(u, p)` otherwise. Returning `true` ends
  the branch. `u` is the state of the branch, which is overwritten by later steps: copy
  it to keep it.
- `state_func = u -> norm(u)^2/2`: the scalar of the state printed in the column `K(u)` of
  the status table.
- `step_method = ConstantStepSize()`: how the arclength step is chosen, a
  [`ConstantStepSize`](@ref), an [`AdaptiveStepSize`](@ref) or another
  [`Continuation.StepMethod`](@ref).
- `ds_init = 1.0`: the first step of each branch.
- `ds_min = 1e-6*ds_init`, `ds_max = 10*ds_init`: the smallest and largest step. A step
  rejected below `ds_min` raises an error.
- `max_steps = 10_000`: the largest number of points of each branch.
- `arclength = UnweightedArclength()`: the inner product in which arclengths, and so the
  steps, are measured, an [`ArclengthNorm`](@ref).

# Prediction
The tangent to the branch is the solution of a bordered linear system, solved with GMRES.
- `predict_maxiter = 100`: the largest number of GMRES iterations.
- `predict_rtol = 1e-12`: the GMRES tolerance on the residual relative to the right-hand
  side.

# Correction
Each predicted point is corrected onto the branch with Newton's method, whose linear
systems are solved with GMRES.
- `res_tol = 1e-10`: a corrected point is accepted when the norm of its residual is below
  `res_tol`.
- `correct_maxiter = 5`: the largest number of Newton iterations.
- `gmres_rtol = 1e-3`: the GMRES tolerance on the residual relative to the right-hand side.
- `gmres_maxiter = 10`: the largest number of GMRES iterations of each Newton iteration.
- `use_nkroots = true`: correct with NKRoots.jl, which adds the options below, instead of
  with a plain Newton–GMRES iteration.

Options used only with `use_nkroots = true`, and passed to NKRoots.jl:
- `correct_dx_norm_tol = 1e-10`: Newton stops when the norm of its update falls below it;
  the point is still accepted only if its residual is below `res_tol`.
- `gmres_m = typemax(Int)`: the number of GMRES iterations between restarts.
- `gmres_min_step = 1e-6`: Newton stops when the length of its step, the norm of the
  update or the trust-region radius, falls below it.
- `use_hookstep = false`: use the trust-region hookstep instead of the line search.
- `Δ_init = 1.0`, `Δ_max = 1e8`, `Δ_min = 1e-8`: the initial, largest and smallest radius
  of the trust region of the hookstep.

# Output
Printed to stdout; each `verbosity` level adds to the one below.
- `verbosity = 0`: 0 nothing; 1 the direction, a status line for every `printevery`-th
  step and each rejected step; 2 the status line of every step and the residual at each
  Newton iteration of the correction (the NKRoots table with `use_nkroots`); 3 the GMRES
  iterations of the correction and of the prediction.
- `printevery = 1`: at verbosity 1, the status line is printed every `printevery` steps.
"""
@with_kw struct COpts{F1, F2, S<:StepMethod, A<:ArclengthNorm}
    # continuation options
    callback::F1                 = (u, p)->false         # user-defined callback(u, p) or callback(u, p, dir); true stops the branch
    state_func::F2               = u->norm(u)^2/2        # tracked state of function during continuation
    step_method::S               = ConstantStepSize()    # method used to determine step size at each iteration
    ds_init::Float64             = 1.0                   # initial step size along continuation curve
    ds_min::Float64              = 1e-6*ds_init          # smallest step size; a rejection below it raises an error
    ds_max::Float64              = 10*ds_init            # largest step size
    max_steps::Int               = 10_000                # maximum number of points on each branch
    arclength::A                 = UnweightedArclength() # inner product defining the arclength, and so ds

    # prediction options
    predict_maxiter::Int         = 100                   # maximum number of iterations to solve for tangent direciton
    predict_rtol::Float64        = 1e-12                 # GMRES relative stopping tolerance for prediction

    # correction options
    res_tol::Float64             = 1e-10                 # absolute tolerance on the norm of the residual of a corrected point
    correct_maxiter::Int         = 5                     # maximum number of Newton iterations
    correct_dx_norm_tol::Float64 = 1e-10                 # tolerance on correction step size
    gmres_rtol::Float64          = 1e-3                  # GMRES relative stopping tolerance
    gmres_maxiter::Int           = 10                    # maximum number of GMRES iterations
    gmres_m::Int                 = typemax(Int)          # GMRES restart iterations
    gmres_min_step::Float64      = 1e-6                  # GMRES minimum step tolerance
    Δ_init::Float64              = 1.0                   # initial trust region radius
    Δ_max::Float64               = 10^8                  # maximum trust region radius
    Δ_min::Float64               = 10^-8                 # minimum trust region radius
    use_nkroots::Bool            = true                  # use NKRoots.jl package for newton solve in corrector step
    use_hookstep::Bool           = false                 # use Newton-GMRES-hookstep method for corrector step

    # display options, printed to stdout; each verbosity level adds to the one below:
    # 0 nothing, 1 a status line per step, 2 the status of each correction iteration,
    # 3 the GMRES iterations of the correction and the prediction
    verbosity::Int               = 0                     # verbosity level, 0 to 3
    printevery::Int              = 1                     # print every `n` steps at verbosity 1
end

_convert_opts(opts) = NKRoots.Options(maxiter        = opts.correct_maxiter,
                                      verbose        = opts.verbosity >= 2,
                                      gmres_verbose  = opts.verbosity >= 3,
                                      dx_norm_tol    = opts.correct_dx_norm_tol,
                                      r_norm_tol     = opts.res_tol,
                                      gmres_maxiter  = opts.gmres_maxiter,
                                      gmres_rel_rtol = opts.gmres_rtol,
                                      gmres_m        = opts.gmres_m,
                                      min_step       = opts.gmres_min_step,
                                      use_hookstep   = opts.use_hookstep,
                                      Δ_init         = opts.Δ_init,
                                      Δ_max          = opts.Δ_max,
                                      Δ_min          = opts.Δ_min)
