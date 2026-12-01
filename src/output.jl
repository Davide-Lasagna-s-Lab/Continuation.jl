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

# the residual of the correction at the predicted point, before any update
display_correction(iter, r_norm) =
    (@printf("|   correction %3d: ‖r‖ = %5.3e\n", iter, r_norm); flush(stdout))

# one Newton iteration of the correction: the residual after the update, and the number
# of iterations and relative residual of the GMRES solve that gave the update
display_correction(iter, r_norm, gmres_iters, gmres_rel_res) =
    (@printf("|   correction %3d: ‖r‖ = %5.3e, GMRES %d its, rel. res %5.3e\n",
             iter, r_norm, gmres_iters, gmres_rel_res); flush(stdout))

# the number of iterations and relative residual of the GMRES tangent solve of the prediction
display_prediction(gmres_iters, gmres_rel_res) =
    (@printf("|   prediction    :                  GMRES %d its, rel. res %5.3e\n", gmres_iters, gmres_rel_res); flush(stdout))

display_rejection(p, ds, reason) = (@printf("| step rejected at p = % 5.2e with ds = %2.2e: %s\n", p, ds, reason); flush(stdout))

display_max_steps(max_steps) = (println("maximum number of steps, $max_steps, reached"); flush(stdout))
