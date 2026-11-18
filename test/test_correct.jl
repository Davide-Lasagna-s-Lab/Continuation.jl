@testset "Correction step           " begin
    # construct problem
    xi      = Continuation.CState([1.0], -1.0)
    xf      = copy(xi)
    xs      = similar(xi)
    xs_prev = similar(xi)
    xp      = similar(xi)
    dx      = similar(xi)
    F       = Continuation.CResidual(xs, xp, G)
    L       = Continuation.CSystem(xf, xs, xs_prev, xp, Gx(copy(xi.u)), ones(1))

    for dir in (Forward(), Backward()), use_nkroots in [false, true]
        # continuation options
        opts = COpts(predict_verbose = false,
                     correct_verbose = false,
                     ds_init         = 0.5,
                     res_tol         = 1e-12,
                     use_nkroots     = use_nkroots
                     )

        # correct onto continuation curve
        Continuation.predict!(L, opts.ds_init, dir, opts)
        Continuation.correct!(F, L, xf, dx, opts)

        # test orthogonality with predicted direction
        tmp1  = similar(xi); tmp2  = similar(xi)
        tmp1 .= xp .- xi;    tmp2 .= xf .- xp
        @test dot(tmp1, tmp2) < 1e-12

        # test zero residual
        @test G(xf.u, xf.p) < 1e-12
    end
end
