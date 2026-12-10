@testset "Continuation state vector " begin
    # constructor
    x = Continuation.CState(zeros(3), randn())
    @test x isa Continuation.CState{Vector{Float64}, Float64}
    @test_nowarn x.p = 1.0

    # array interface
    @test similar(x) isa Continuation.CState{Vector{Float64}, Float64}
    @test length(x) == 4
    @test x[rand(1:3)] == 0; @test x[4] == x.p
    @test_throws BoundsError x[0]; @test_throws BoundsError x[5]

    # linear algebra
    x = Continuation.CState(ones(3), Float64(π))
    @test Continuation.norm(x) == sqrt(3 + π^2)

    # broadcasting
    alloc1(x, y, z) = (@allocated z .= y .+ x)
    alloc2(x, y)    = (@allocated y .+= x)
    alloc3(x)       = (@allocated x .*= 5.0)
    x = Continuation.CState(ones(3), Float64(π))
    y = Continuation.CState(ones(3), 1.0)
    z = similar(x)
    y .+= x
    @test y.u == 2*ones(3); @test y.p == π + 1.0
    @test alloc1(x, y, z) == alloc2(x, y) == alloc3(x) == 0

    # copy is independent of the original, also when u is not indexed by its entries
    c = copy(x)
    @test c == x && c.u !== x.u
    m = Continuation.CState(Continuation.MVector(([1.0, 2.0], [3.0, 4.0]), 2.0), 0.5)
    mc = copy(m)
    @test mc.u.x == m.u.x && mc.u.d == m.u.d && mc.p == m.p && mc.u !== m.u
end
