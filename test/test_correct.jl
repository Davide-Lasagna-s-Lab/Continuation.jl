@testset "Correction step           " begin
    # construct problem
    xi   = FlowContinuation.CState([1.0], -1.0)
    xf   = similar(xi); xf .= xi
    xp   = similar(xi); xp .= xi
    Gu   = Gx(copy(xi.u))
    Gp   = ones(1)
    xs   = similar(xp)
    opts = COpts(maxiter         = 10,
                 predict_verbose = false,
                 correct_verbose = false,
                 ds_init         = 0.5,
                 res_tol         = 1e-12)
    b    = similar(xi)
    dx   = similar(xi)
    L    = FlowContinuation.CSystem(xi, G, Gu, update!)

    for dir in [:forward, :backward]
        # correct onto continuation curve
        FlowContinuation.predict!(xp, Gu, Gp, xs, zero(xs), opts.ds_init, dir, opts)
        FlowContinuation.correct!(xf, L, b, xs, xp, dx, opts)

        # test orthogonality with predicted direction
        tmp1  = similar(xi); tmp2  = similar(xi)
        tmp1 .= xp .- xi;    tmp2 .= xf .- xp
        @test dot(tmp1, tmp2) < 1e-12

        # test zero residual
        @test G(xf.u, xf.p) < 1e-12
    end
end
