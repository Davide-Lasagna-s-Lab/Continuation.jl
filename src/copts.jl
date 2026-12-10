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
Each predicted point is corrected onto the branch with the Newton–Krylov solver
`NKRoots.nkroot!`, with these options:
- `res_tol = 1e-10`: a corrected point is accepted when the norm of its residual is below
  `res_tol` (`tol`).
- `correct_maxiter = 5`: the largest number of Newton iterations (`maxiter`).
- `gmres_rtol = 1e-3`: the GMRES tolerance on the residual relative to the right-hand
  side (`krylov_tol`).
- `gmres_maxiter = 10`: the largest dimension of the Krylov space of each Newton
  iteration (`krylov_dim`).
- `use_hookstep = false`: restrict each Newton step to a trust region, with the hookstep
  (`globalisation = :hookstep`), instead of taking the GMRES step as it is
  (`globalisation = :none`).
- `Δ_init = 1.0`, `Δ_max = 1e8`: the initial and largest radius of the trust region
  (`Δ`, `Δmax`).
- `nkroots_eta = 1e-3`: the smallest ratio of the actual to the predicted reduction of
  the squared residual for a hookstep to be accepted (`eta`).
- `nkroots_precond = nothing`: a right preconditioner of the Newton system (`precond`).
- `nkroots_flexible = false`: keep the preconditioned Arnoldi vectors (`flexible`).
- `nkroots_callback = info -> false`: called at the start and after every Newton
  iteration with NKRoots' `info`; returning `true` ends the correction (`callback`).

# Output
Printed to stdout; each `verbosity` level adds to the one below.
- `verbosity = 0`: 0 nothing; 1 the direction, a status line for every `printevery`-th
  step and each rejected step; 2 the status line of every step, the GMRES solve of each
  prediction and the table that NKRoots.jl prints for each correction; 3 the GMRES
  iterations of the prediction.
- `printevery = 1`: at verbosity 1, the status line is printed every `printevery` steps.
"""
@with_kw struct COpts{F1, F2, F3, S<:StepMethod, A<:ArclengthNorm, P, T}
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
    gmres_rtol::Float64          = 1e-3                  # GMRES relative stopping tolerance
    gmres_maxiter::Int           = 10                    # largest dimension of the Krylov space of a Newton iteration
    Δ_init::Float64              = 1.0                   # initial trust region radius
    Δ_max::Float64               = 10^8                  # maximum trust region radius
    use_hookstep::Bool           = false                 # restrict the Newton steps of the correction to a trust region
    nkroots_precond::P           = nothing               # preconditioner to use with NKRoots.jl
    nkroots_flexible::Bool       = false                 # use flexible GMRES solver
    nkroots_callback::F3         = info->false           # callback function for NKRoots.jl
    nkroots_eta::T               = 1e-3                  # smallest ratio of the actual to predicted reduction of residual for a NKRoots.jl step

    # display options, printed to stdout; each verbosity level adds to the one below:
    # 0 nothing, 1 a status line per step, 2 the prediction and the NKRoots table of each
    # correction, 3 the GMRES iterations of the prediction
    verbosity::Int               = 0                     # verbosity level, 0 to 3
    printevery::Int              = 1                     # print every `n` steps at verbosity 1
end

_convert_opts(opts::COpts) = (precond        = opts.nkroots_precond,
                              flexible       = opts.nkroots_flexible,
                              krylov_dim     = opts.gmres_maxiter,
                              krylov_tol     = opts.gmres_rtol,
                              globalisation  = opts.use_hookstep ? :hookstep : :none,
                              trust          = :classical,
                              acceleration   = :none,
                              Δ              = opts.Δ_init,
                              Δmax           = opts.Δ_max,
                              eta            = opts.nkroots_eta,
                              maxiter        = opts.correct_maxiter,
                              tol            = opts.res_tol,
                              verbose        = opts.verbosity >= 2,
                              io             = stdout,
                              callback       = opts.nkroots_callback)
