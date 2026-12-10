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
`NKRoots.nkroot!`.
- `res_tol = 1e-10`: a corrected point is accepted when the norm of its residual is below
  `res_tol`; passed to `nkroot!` as `tol`.
- `correct_maxiter = 5`: the largest number of Newton iterations; passed as `maxiter`.
- `nkroots_opts = (; globalisation = :none)`: the other keyword arguments of `nkroot!`, as
  a `NamedTuple`, passed as they are; see the docstring of `NKRoots.nkroot!` for them.
  Those it leaves out take the defaults of `nkroot!`. The default takes the GMRES step as
  it is, Newton's method without a trust region; for example
  `nkroots_opts = (; globalisation = :hookstep, Δ = 1.0, krylov_dim = 10)` restricts the
  steps to a trust region. It must not contain `tol`, `maxiter`, `verbose` or `io`, which
  are set from `res_tol`, `correct_maxiter` and `verbosity`.

# Output
Printed to stdout; each `verbosity` level adds to the one below.
- `verbosity = 0`: 0 nothing; 1 the direction, a status line for every `printevery`-th
  step and each rejected step; 2 the status line of every step, the GMRES solve of each
  prediction and the table that NKRoots.jl prints for each correction; 3 the GMRES
  iterations of the prediction.
- `printevery = 1`: at verbosity 1, the status line is printed every `printevery` steps.
"""
@with_kw struct COpts{F1, F2, S<:StepMethod, A<:ArclengthNorm, K<:NamedTuple}
    # continuation options
    callback::F1                 = (u, p)->false             # user-defined callback(u, p) or callback(u, p, dir); true stops the branch
    state_func::F2               = u->norm(u)^2/2            # tracked state of function during continuation
    step_method::S               = ConstantStepSize()        # method used to determine step size at each iteration
    ds_init::Float64             = 1.0                       # initial step size along continuation curve
    ds_min::Float64              = 1e-6*ds_init              # smallest step size; a rejection below it raises an error
    ds_max::Float64              = 10*ds_init                # largest step size
    max_steps::Int               = 10_000                    # maximum number of points on each branch
    arclength::A                 = UnweightedArclength()     # inner product defining the arclength, and so ds

    # prediction options
    predict_maxiter::Int         = 100                       # maximum number of iterations to solve for tangent direciton
    predict_rtol::Float64        = 1e-12                     # GMRES relative stopping tolerance for prediction

    # correction options
    res_tol::Float64             = 1e-10                     # absolute tolerance on the norm of the residual of a corrected point
    correct_maxiter::Int         = 5                         # maximum number of Newton iterations
    nkroots_opts::K              = (; globalisation = :none) # other keyword arguments of NKRoots.nkroot!

    # display options, printed to stdout; each verbosity level adds to the one below:
    # 0 nothing, 1 a status line per step, 2 the prediction and the NKRoots table of each
    # correction, 3 the GMRES iterations of the prediction
    verbosity::Int               = 0                         # verbosity level, 0 to 3
    printevery::Int              = 1                         # print every `n` steps at verbosity 1
end

# the keyword arguments of NKRoots.nkroot!: those of `opts.nkroots_opts`, and those that
# Continuation sets from its own options
_convert_opts(opts::COpts) = (; opts.nkroots_opts...,
                                tol     = opts.res_tol,
                                maxiter = opts.correct_maxiter,
                                verbose = opts.verbosity >= 2,
                                io      = stdout)

# the keywords of nkroot! that Continuation sets, and the options of COpts that set them
const _NKROOTS_SET = (tol = "res_tol", maxiter = "correct_maxiter", verbose = "verbosity",
                      io = "verbosity (output goes to stdout)")

# Errors if `opts.nkroots_opts` sets a keyword of nkroot! that Continuation sets.
function _check_nkroots_opts(opts::COpts)
    for k in keys(opts.nkroots_opts)
        haskey(_NKROOTS_SET, k) && throw(ArgumentError(
            "nkroots_opts must not contain `$k`, which is set from $(_NKROOTS_SET[k]) of COpts"))
    end
    return nothing
end
