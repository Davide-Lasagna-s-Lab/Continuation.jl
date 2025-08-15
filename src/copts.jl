# Options for continuation computation.



@with_kw struct COpts{F1, F2}
    # continuation options
    maxiter::Int          = 5                # maximum number of Newton iterations
    res_tol::Float64      = 1e-16            # residual tolerance for nonlinear solution
    ds::Float64           = 1.0              # step size along arclength
    callback::F1          = (u, p)->false    # user-defined callback function
    state_func::F2        = u->norm(u)^2/2 # tracked state of function during continuation

    # prediction options
    predict_maxiter::Int  = 100              # maximum number of iterations to solve for tangent direciton
    predict_rtol::Float64 = 1e-12            # GMRES relative stopping tolerance for prediction

    # correction options
    correct_maxiter::Int  = 10               # maximum number of GMRES iterations
    correct_rtol::Float64 = 1e-3             # GMRES relative stopping tolerance

    # display options
    io::IO                = stdout           # where to print outputs from optimisation
    verbose::Bool         = false            # print state at each step along continuation
    correct_verbose::Bool = false            # print GMRES iteration status
    predict_verbose::Bool = false            # printf GMRES iteration status during prediction
end
