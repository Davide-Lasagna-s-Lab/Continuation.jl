@testset "Predictor step            " begin
    # construct problem
    x    = Continuation.CState(randn(1), randn())
    xs   = zero(x)
    xs_prev = zero(x)
    xp   = zero(x)
    rhs  = zero(x)
    L = Continuation.CSystem(x, xs, xs_prev, xp, Gx(copy(x.u)), ones(1))
    opts = COpts(predict_verbose = false,
                 ds_init         = rand())

    for s in (1.0, -1.0)
        # the border (0, s) of the first step sets the sign of the parameter step
        xs.u .= 0; xs.p = s
        @test_nowarn Continuation.predict!(L, rhs, opts.ds_init, opts)
        @test sign(xs.p) == s

        # check if prediction is ds away from original
        tmp = similar(x); tmp .= xp .- x
        @test norm(tmp) ≈ opts.ds_init

        # check if null-space condition is satisfied
        @test norm(L.Gu*xs.u + L.Gp*xs.p) < 1e-12
    end

    # at the fold of G = x² + p, where Gu = 0, the tangent is along x and keeps the
    # orientation of the border
    x.u .= 0; x.p = 0
    Continuation.update!(L)
    for s in (1.0, -1.0)
        xs.u .= s; xs.p = 0.1
        Continuation.predict!(L, rhs, opts.ds_init, opts)
        @test xs.u[1] ≈ s && abs(xs.p) < 1e-12
        @test norm(L.Gu*xs.u + L.Gp*xs.p) < 1e-12
    end
end
