# Corrector step for pseudo-arclength continuation

# Correct `x` onto the branch, in place, with NKRoots.nkroot!. Returns the norm of the
# residual at the returned `x`, the number of Newton iterations and whether the residual
# is below `opts.res_tol`. `L` is left linearised about the returned `x`.
function correct!(F, L, x, opts)
    # nkroot! needs a finite residual at its starting point, so at a point where the
    # residual is not finite (NaN for a shooting point whose period is not positive) the
    # correction does not converge, after no iterations
    res = norm(F(x))
    if isfinite(res)
        # nkroot! linearises L about x, with update!(L, x, r), at the start of each of its
        # iterations, so not about the point it returns
        out = nkroot!(F, L, x; _convert_opts(opts)...)
        iters, res = out.iter, out.res
    else
        iters = 0
    end
    update!(L)

    return res, iters, res < opts.res_tol
end
