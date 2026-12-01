# Corrector step for pseudo-arclength continuation

# Correct `x` onto the branch, in place. Returns the norm of the residual at the returned
# `x`, the number of Newton iterations and whether the residual is below `opts.res_tol`.
# `L` is left linearised about the returned `x`.
function correct!(F, L, x, dx, opts)
    if opts.use_nkroots
        # nkroot! linearises again only after the steps it accepts
        update!(L)
        _, iters, res, _, _ = nkroot!(F, L, x, _convert_opts(opts))
    else
        res, iters = _newton_gmres(F, L, x, dx, opts.res_tol,
                                                opts.correct_maxiter,
                                                opts.gmres_rtol,
                                                opts.gmres_maxiter,
                                                opts.verbosity)
    end

    return res, iters, res < opts.res_tol
end

# Newton-GMRES with at most `correct_maxiter` updates of `x`. Returns the norm of the
# residual at the returned `x` and the number of updates. Prints each iteration at
# `verbosity` 2 and above, and the GMRES iterations at 3.
function _newton_gmres(F, L, x, dx, res_tol, correct_maxiter, rel_rtol, gmres_maxiter, verbosity)
    iters  = 0
    r      = F(x)
    r_norm = norm(r)
    verbosity >= 2 && display_correction(iters, r_norm)
    while r_norm >= res_tol && iters < correct_maxiter
        update!(L)

        dx .*= 0.0
        _, gmres_res, gmres_iters = GMRES.gmres!(dx, L, r, rel_rtol=rel_rtol,
                                                           maxiter=gmres_maxiter,
                                                           verbose=verbosity >= 3)
        x .-= dx
        iters += 1
        gmres_rel_res = gmres_res/r_norm

        r      = F(x)
        r_norm = norm(r)
        verbosity >= 2 && display_correction(iters, r_norm, gmres_iters, gmres_rel_res)
    end

    # linearise about the returned x for the next prediction
    update!(L)

    return r_norm, iters
end
