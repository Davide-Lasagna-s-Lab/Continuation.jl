# Corrector step for pseudo-arclength continuation

function correct!(x, L, b, xs, xp, dx, opts)
    # set first guess to prediction
    x .= xp

    # newton iterations
    iters = 0
    res   = 0.0
    while iters <= opts.maxiter
        # update linear system
        update!(L, b, x, xs, xp)

        # check tolerances
        (res = norm(b)) < opts.res_tol && break

        # solve GMRES-hookstep problem
        dx .*= 0.0
        GMRES.gmres!(dx, L, b, rel_rtol=opts.correct_rtol,
                                maxiter=opts.correct_maxiter,
                                verbose=opts.correct_verbose)

        # update solution
        x .+= dx

        # update iterations
        iters += 1
    end

    return res, iters
end
