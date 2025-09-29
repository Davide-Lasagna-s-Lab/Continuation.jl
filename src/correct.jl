# Corrector step for pseudo-arclength continuation

function correct!(F, L, x, dx, opts)
    if opts.use_nkroots
        _, iters, res, _, _ = nkroot!(F, L, x, _convert_opts(opts))
    else
        res, iters = _newton_gmres(F, L, x, dx, opts.res_tol,
                                                opts.correct_maxiter,
                                                opts.gmres_rtol,
                                                opts.gmres_maxiter,
                                                opts.correct_verbose)
    end

    return res, iters
end

function _newton_gmres(F, L, x, dx, res_tol, correct_maxiter, rel_rtol, gmres_maxiter, verbose)
    # newton iterations
    iters  = 0
    r_norm = 0.0
    while iters <= correct_maxiter
        # check tolerances
        r = F(x)
        (r_norm = norm(r)) < res_tol && break

        # update linear system
        update!(L)

        # solve GMRES-hookstep problem
        dx .*= 0.0
        GMRES.gmres!(dx, L, r, rel_rtol=rel_rtol,
                                maxiter=gmres_maxiter,
                                verbose=verbose)

        # update solution
        x .-= dx

        # update iterations
        iters += 1
    end

    # final update for linear systems
    update!(L)

    return r_norm, iters
end
