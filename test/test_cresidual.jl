@testset "Continuation residual     " begin
    # construct residual
    x = FlowContinuation.CState(randn(1), randn())
    xs = zero(x); xs.u[1] = randn(); xs.p = randn()
    xp = zero(x); xp.u[1] = randn(); xp.p = randn()
    F = FlowContinuation.CResidual(xs, xp, G)

    # test correct value
    out = similar(x)
    F(out, x)
    @test out.u == [x.p + x.u[1]^2]
    @test out.p == (x.u[1] - xp.u[1])*xs.u[1] + (x.p - xp.p)*xs.p
    out .= F(x)
    @test out.u == [x.p + x.u[1]^2]
    @test out.p == (x.u[1] - xp.u[1])*xs.u[1] + (x.p - xp.p)*xs.p

    # test is residual keeps track of updates
    xs.u[1] = randn(); xs.p = randn()
    xp.u[1] = randn(); xp.p = randn()
    F(out, x)
    @test out.u == [x.p + x.u[1]^2]
    @test out.p == (x.u[1] - xp.u[1])*xs.u[1] + (x.p - xp.p)*xs.p
    out .= F(x)
    @test out.u == [x.p + x.u[1]^2]
    @test out.p == (x.u[1] - xp.u[1])*xs.u[1] + (x.p - xp.p)*xs.p

    # test allocation
    fun1(out, x) = @allocated F(out, x)
    fun2(x)      = @allocated F(x)
    @test fun1(out, x) == 0
    @test fun2(x)      == 0
end
