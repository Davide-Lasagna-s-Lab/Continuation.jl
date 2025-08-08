# Options for continuation computation.

@with_kw struct COpts
    # continuation options
    maxiter               = 5     # maximum number of Newton iterations
    res_tol               = 1e-16 # residual tolerance for nonlinear solution

    # prediction options
    predict_verbose::Bool = false # printf GMRES iteration status during prediction
    predict_maxiter::Int  = 100   # maximum number of iterations to solve for tangent direciton
    predict_rtol::Float64 = 1e-12 # GMRES relative stopping tolerance for prediction

    # correction options
    correct_verbose::Bool = false # print GMRES iteration status
    correct_maxiter::Int  = 10    # maximum number of GMRES iterations
    correct_rtol::Float64 = 1e-3  # GMRES relative stopping tolerance
end
