@testset "Continuation linear system" begin
    # test constructor
    x = FlowContinuation.CState(randn(1), randn())
    L = FlowContinuation.CSystem(x, G, Gx(zeros(1)), update!)
    @test L isa FlowContinuation.CSystem{Vector{Float64}, Float64, typeof(G), Gx, typeof(update!)}

    # test update
    b  = similar(x);
    xs = similar(x); xs.u[1] = randn(); xs.p = randn()
    xp = similar(x); xp.u[1] = randn(); xp.p = randn()
    @test_nowarn FlowContinuation.update!(L, b, x, xs, xp)
    @test L.xs   == xs
    @test L.Gu.x == x.u
    @test L.Gp   == [1.0]
    @test b.u    == [-x.p - x.u[1]^2]
    @test b.p    == -(x.u[1] - xp.u[1])*xs.u[1] - (x.p - xp.p)*xs.p

    # test multiplication by continuation state vector
    δx  = similar(x); δx.u[1] = randn(); δx.p = randn()
    out = similar(x)
    @test_nowarn mul!(out, L, δx)
    @test out.u[1] == 2*x.u[1]*δx.u[1] + 1.0*δx.p
    @test out.p    == xs.u[1]*δx.u[1] + xs.p*δx.p
end
