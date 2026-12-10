# Predictor step for pseudo-arclength continuation

# Tangent to the branch at `L.x`, from the bordered system
#
#     [Gu  Gp] [τu]   [0]
#     [ xsᵀ  ] [τp] = [1],
#
# whose border `xs` is the tangent at the previous point, or (0, ±1) at the first point
# of a branch. The system is non-singular at folds, where `Gu` is singular, and
# ⟨xs, τ⟩ = 1 keeps the orientation of the branch. The inner product and norm are those
# of the arclength `L.arclength`. `xs` is overwritten with τ/‖τ‖ and
# the prediction `L.xp` with x + ds⋅xs. `rhs` is used as workspace.
function predict!(L, rhs, ds, opts)
    x  = L.x
    xs = L.xs
    xp = L.xp

    rhs.u .= zero.(rhs.u)
    rhs.p  = 1

    # solve for the tangent in `xp`, so that the border `xs` is unchanged during the solve
    xp .= xs
    _, res, iters = GMRES.gmres!(xp, L, rhs, rel_rtol=opts.predict_rtol,
                                             maxiter=opts.predict_maxiter,
                                             verbose=opts.verbosity >= 3)
    opts.verbosity >= 2 && display_prediction(iters, res/norm(rhs), opts.predict_rtol)

    xs .= xp ./ _anorm(L.arclength, xp)
    xp .= x .+ ds.*xs

    return res, iters
end
