@testset "Correction step           " begin
    # construct problem
    xi      = Continuation.CState([1.0], -1.0)
    xf      = copy(xi)
    xs      = zero(xi)
    xs_prev = zero(xi)
    xp      = zero(xi)
    rhs     = zero(xi)
    F       = Continuation.CResidual(xs, xp, G)
    L       = Continuation.CSystem(xf, xs, xs_prev, xp, Gx(copy(xi.u)), ones(1))

    for dir in (Forward(), Backward()), globalisation in (:none, :hookstep)
        # continuation options
        opts = COpts(ds_init         = 0.5,
                     res_tol         = 1e-12,
                     nkroots_opts    = (; globalisation, Δ=1.0)
                     )

        # correct onto continuation curve
        xf .= xi; Continuation.update!(L)
        xs.u .= 0; xs.p = Continuation._sign(dir)
        Continuation.predict!(L, rhs, opts.ds_init, opts)
        xf .= xp
        _, _, converged = Continuation.correct!(F, L, xf, opts)
        @test converged

        # test orthogonality with predicted direction
        tmp1  = similar(xi); tmp2  = similar(xi)
        tmp1 .= xp .- xi;    tmp2 .= xf .- xp
        @test dot(tmp1, tmp2) < 1e-12

        # test zero residual
        @test G(xf.u, xf.p) < 1e-12
    end
end

@testset "Correction with NKRoots   " begin
    xi      = Continuation.CState([1.0], -1.0)
    xs      = zero(xi)
    xp      = zero(xi)
    rhs     = zero(xi)
    F       = Continuation.CResidual(xs, xp, G)

    # predict from xi with step ds and correct with `opts`; returns the corrected point,
    # the result of correct!, the system and the info that NKRoots passed to the callback
    function run(opts; ds=0.5, F=F)
        xf = copy(xi)
        L  = Continuation.CSystem(xf, xs, zero(xi), xp, Gx(copy(xi.u)), ones(1))
        xs.u .= 0; xs.p = 1.0
        Continuation.predict!(L, rhs, ds, opts)
        xf .= xp
        res, iters, converged = Continuation.correct!(F, L, xf, opts)
        return xf, (; res, iters, converged), L
    end
    infos = []
    record = info -> (push!(infos, (; info.iter, info.res, info.globalisation)); false)

    # Newton's method on the augmented system, G(u, p) = u² + p = 0 and the normality
    # condition ⟨x - xp, xs⟩ = 0, solved by hand: the norms of the residual at the
    # predicted point and after each of `n` iterations
    function newton_residuals(n)
        u, p = xp.u[1], xp.p
        aug(u, p) = [u^2 + p, (u - xp.u[1])*xs.u[1] + (p - xp.p)*xs.p]
        rs = [norm(aug(u, p))]
        for _ in 1:n
            δ = [2u 1.0; xs.u[1] xs.p] \ aug(u, p)
            u -= δ[1]; p -= δ[2]
            push!(rs, norm(aug(u, p)))
        end
        return rs
    end

    # with exact linear solves NKRoots takes the same Newton steps, so the system is
    # linearised about each iterate
    x, c, L = run(COpts(; res_tol=1e-12, nkroots_opts=(; globalisation=:none, krylov_tol=1e-14, callback=record)))
    r   = [info.res for info in infos]
    ref = newton_residuals(c.iters)
    @test c.converged && c.iters >= 3 && length(r) == c.iters + 1
    @test all(abs(r[k] - ref[k]) <= 1e-8*ref[k] + 1e-14 for k in eachindex(r))
    @test c.res == r[end]
    @test abs(x.u[1]^2 + x.p) < 1e-12

    # correct! leaves the system linearised about the point it returns
    @test L.Gu.x == x.u

    # the options of nkroots_opts reach nkroot! as they are
    for globalisation in (:none, :hookstep, :backtracking)
        empty!(infos)
        run(COpts(; res_tol=1e-12, nkroots_opts=(; globalisation, callback=record)))
        @test all(info -> info.globalisation === globalisation, infos)
    end
    _, c, _ = run(COpts(; res_tol=1e-300, correct_maxiter=1))
    @test c.iters == 1 && !c.converged
    _, c, _ = run(COpts(; res_tol=1e-12, nkroots_opts=(; callback=info -> true)))
    @test c.iters == 0 && !c.converged

    # a residual that is not finite at the predicted point gives no convergence, after no
    # iterations, instead of an error inside nkroot!
    Fnan = Continuation.CResidual(xs, xp, (x, p) -> NaN)
    _, c, _ = run(COpts(; res_tol=1e-12); F=Fnan)
    @test c.iters == 0 && !c.converged && isnan(c.res)

    # nkroots_opts cannot set the keywords that Continuation sets from its own options
    for (k, option) in ((:tol, "res_tol"), (:maxiter, "correct_maxiter"),
                        (:verbose, "verbosity"), (:io, "verbosity"))
        @test_throws "nkroots_opts must not contain `$k`, which is set from $option" continuation!(
            [1.0], -1.0, (-5, 1), G, Gx([1.0]), [1.0], COpts(; nkroots_opts=NamedTuple{(k,)}((1,))))
    end

    # its table is printed from verbosity 2
    @test isempty(capture_stdout(() -> run(COpts(; res_tol=1e-12, verbosity=0))))
    @test occursin("Jacobian products",
                   capture_stdout(() -> run(COpts(; res_tol=1e-12, verbosity=2))))
end
