@testset "Continuation linear system" begin
    # test constructor
    x = FlowContinuation.CState(randn(1), randn())
    xs = similar(x)
    xs_prev = similar(x)
    xp = similar(x)
    L = FlowContinuation.CSystem(x, xs, xs_prev, xp, Gx(zeros(1)), randn(1))
    @test L isa FlowContinuation.CSystem{Vector{Float64}, Float64, Gx}

    # test update
    xs.u[1] = randn(); xs.p = randn()
    xp.u[1] = randn(); xp.p = randn()
    @test_nowarn FlowContinuation.update!(L)
    @test L.xs   == xs
    @test L.xp   == xp
    @test L.Gu.x == x.u
    @test L.Gp   == [1.0]

    # test multiplication by continuation state vector
    δx  = similar(x); δx.u[1] = randn(); δx.p = randn()
    out = similar(x)
    @test_nowarn mul!(out, L, δx)
    fun(out, L, dx) = @allocated mul!(out, L, dx)
    @test fun(similar(x), L, δx) == 0
    @test out.u[1] == 2*x.u[1]*δx.u[1] + 1.0*δx.p
    @test out.p    == xs.u[1]*δx.u[1] + xs.p*δx.p
end
