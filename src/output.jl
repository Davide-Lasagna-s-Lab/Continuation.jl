# Printed output of continuation!, to stdout, at the levels of `COpts.verbosity`.

# ~~~ Header ~~~
const header = "+-----------+------------+----------+----------+-------+-----------+----------+\n"*
               "|     p     |    K(u)    |    Δs    |   ||e||  | iters |  pred_res | pred_its |\n"*
               "+-----------+------------+----------+----------+-------+-----------+----------+\n"

display_header() = (print(header); flush(stdout))

display_direction(dir::ContinuationDirection) = (println("Direction: ", nameof(typeof(dir))); flush(stdout))


# ~~~ Display State ~~~
# `iters` is the number of Newton iterations of the correction, `pred_its` the number of
# GMRES iterations of the tangent solve of the prediction
function display_status(p, u, ds, corr_res, corr_iters, pred_res, pred_iters, opts::COpts)
    @printf("| % 5.2e | % 5.3e | %2.2e | %5.2e | %5d | %5.3e | %8d |\n",
            p, opts.state_func(u), ds, corr_res, corr_iters, pred_res, pred_iters)
    flush(stdout)
    return nothing
end

# the GMRES tangent solve of the prediction: whether it reached the relative residual
# `rtol`, its number of iterations and its relative residual, in the form of the line
# that ends the table NKRoots.jl prints for the correction that follows
function display_prediction(gmres_iters, gmres_rel_res, rtol)
    mark = gmres_rel_res < rtol ? "✓ prediction converged" : "✗ prediction maxiter reached"
    @printf("  %s: %d GMRES iterations, rel. res = %.3e\n", mark, gmres_iters, gmres_rel_res)
    flush(stdout)
end

display_rejection(p, ds, reason) = (@printf("| step rejected at p = % 5.2e with ds = %2.2e: %s\n", p, ds, reason); flush(stdout))

display_max_steps(max_steps) = (println("maximum number of steps, $max_steps, reached"); flush(stdout))
