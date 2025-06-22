export continuation!

"""
    This function will take a starting solution, a parameter range, a set of
    options, and the required linearised operators to compute. It will then
    the Jacobian vector product. The current solution is assumed to be the
    solution of the governing equation at the starting parameter value. First
    the predicted value is established (via tangent null space computation,
    natural continuation, etc.). This predicted value is then corrected using
    the Newton solver. Any adapative step size modifications are made during
    this step or afterwards.
"""
function continuation!(x, prng::NTuple{2, Real}, ψ, hist, opts)
    # find predicted location
    # correct prediction using Newton solver
    # modify step size
    # loop back to top and repeat until p >= prng[2]
    # if p > prng[2], then interpolate between last and penultimate values as final predictor
    # solve basic newton method to get solution at final value
    # return history (contains parameter values, and tracked values at each solution)
end
