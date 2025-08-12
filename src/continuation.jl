export continuation!

# TODO: move Newton-GMRES-hookstep solver to separate package to avoid reimplimentation
# TODO: use NKRoots.jl package for correct step

"""
    The docs.
"""
function continuation!(u::X, prng::NTuple{2, Real}, G, Gu, Gp::X, opts::COpts=COpts()) where {X}
    # form continuation state
    x  = CState(u, prng[1])
    xp = similar(x)
    xs = similar(x)
    dx = similar(x)
    b  = similar(x)

    # form augmented linear system
    L = CSystem(x, G, Gu, Gp)

    # callback
    opts.callback(x.u, x.p) && return x.u, x.p

    # loop over range of parameter values
    while prng[1] <= x.p <= prng[2]
        # get next step in continuation
        xp .= x
        predict!(xp, Gu, Gp, xs, opts)
        correct!(x, L, b, xs, xp, dx, opts)

        # callback
        opts.callback(x.u, x.p) && break
    end

    return x.u, x.p
end
