# Options for continuation computation.



@with_kw struct COpts{F}
    # continuation options
    maxiter::Int          = 5             # maximum number of Newton iterations
    res_tol::Float64      = 1e-16         # residual tolerance for nonlinear solution
    ds::Float64           = 1.0           # step size along arclength
    callback::F           = (u, p)->false # user-defined callback function

    # prediction options
    predict_verbose::Bool = false         # printf GMRES iteration status during prediction
    predict_maxiter::Int  = 100           # maximum number of iterations to solve for tangent direciton
    predict_rtol::Float64 = 1e-12         # GMRES relative stopping tolerance for prediction

    # correction options
    correct_verbose::Bool = false         # print GMRES iteration status
    correct_maxiter::Int  = 10            # maximum number of GMRES iterations
    correct_rtol::Float64 = 1e-3          # GMRES relative stopping tolerance
end
