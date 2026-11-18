# Options for continuation computation.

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
    use_nkroots::Bool            = false                 # use NKRoots.jl package for newton solve in corrector step
    use_hookstep::Bool           = false                 # use Newton-GMRES-hookstep method for corrector step

    # display options
    io::IO                       = stdout                # where to print outputs from optimisation
    verbose::Bool                = false                 # print state at each step along continuation
    printevery::Int              = 1                     # print every `n` iterations
    correct_verbose::Bool        = false                 # print GMRES iteration status
    predict_verbose::Bool        = false                 # printf GMRES iteration status during prediction
end

_convert_opts(opts) = NKRoots.Options(maxiter        = opts.correct_maxiter,
                                      verbose        = opts.correct_verbose,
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
