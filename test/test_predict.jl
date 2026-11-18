@testset "Predictor step            " begin
    # construct problem
    x    = Continuation.CState(randn(1), randn())
    xs   = similar(x)
    xs_prev = similar(x)
    xp   = similar(x)
    L = Continuation.CSystem(x, xs, xs_prev, xp, Gx(copy(x.u)), ones(1))
    opts = COpts(predict_verbose = false,
                 ds_init         = rand())

    # call predict method
    for dir in (Forward(), Backward())
        # with no previous tangent the direction sets the sign of the parameter step
        L.xs_prev .= 0
        @test_nowarn Continuation.predict!(L, opts.ds_init, dir, opts)
        @test sign(xs.p) == (dir isa Forward ? 1 : -1)

        # check if prediction is ds away from original
        tmp = similar(x); tmp .= xp .- x
        @test norm(tmp) ≈ opts.ds_init

        # check if null-space condition is satisfied
        @test norm(L.Gu*xs.u + L.Gp*xs.p) < 1e-12
    end
end
