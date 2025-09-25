@testset "Predictor step            " begin
    # construct problem
    x    = FlowContinuation.CState(randn(1), randn())
    xs   = similar(x)
    xs_prev = similar(x)
    xp   = similar(x)
    L = FlowContinuation.CSystem(x, xs, xs_prev, xp, Gx(copy(x.u)), ones(1), update!)
    opts = COpts(predict_verbose = false,
                 ds_init         = rand())

    # TODO: add allocation tests

    # call predict method
    for dir in [:forward, :backward]
        @test_nowarn FlowContinuation.predict!(L, opts.ds_init, dir, opts)

        # check if prediction is ds away from original
        tmp = similar(x); tmp .= xp .- x
        @test norm(tmp) ≈ opts.ds_init

        # check if null-space condition is satisfied
        @test norm(L.Gu*xs.u + L.Gp*xs.p) < 1e-12
    end
end
