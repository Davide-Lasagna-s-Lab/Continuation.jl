# ~~~ Header ~~~
const header = "+-----------+------------+----------+----------+-------+-----------+\n"*
               "|     p     |    K(u)    |    Δs    |   ||e||  | iters |  pred_res |\n"*
               "+-----------+------------+----------+----------+-------+-----------+\n"

display_header(io::IO) = (print(io, header); flush(io))

display_direction(io::IO, dir::ContinuationDirection) = (println(io, "Direction: ", nameof(typeof(dir))); flush(io))


# ~~~ Display State ~~~
function display_status(io::IO, p, u, ds, corr_res, corr_iters, pred_res, opts::COpts)
    str = @sprintf "| % 5.2e | % 5.3e | %2.2e | %5.2e | %5d | %5.3e |\n" p opts.state_func(u) ds corr_res corr_iters pred_res
    print(io, str)
    flush(io)
    return nothing
end

display_rejection(io::IO, p, ds, reason) = (@printf(io, "| step rejected at p = % 5.2e with ds = %2.2e: %s\n", p, ds, reason); flush(io))

display_max_steps(io::IO, max_steps) = (println(io, "maximum number of steps, $max_steps, reached"); flush(io))
