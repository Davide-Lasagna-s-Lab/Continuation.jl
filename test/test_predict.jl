@testset "Predictor step            " begin
    # construct problem
    x    = FlowContinuation.CState(randn(1), randn())
    xp   = similar(x); xp .= x
    L    = Gx(copy(x.u))
    Gr   = ones(1)
    xs   = similar(xp)
    opts = COpts(predict_verbose = false,
                 ds_init         = rand())

    # call predict method
    @test_nowarn FlowContinuation.predict!(xp, L, Gr, xs, zero(xs), opts.ds_init, opts)

    # check if prediction is ds away from original
    tmp = similar(x); tmp .= xp .- x
    @test norm(tmp) ≈ opts.ds_init

    # check if null-space condition is satisfied
    @test norm(L*xs.u + Gr*xs.p) < 1e-12
end
