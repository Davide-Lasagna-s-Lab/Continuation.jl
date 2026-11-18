@testset "Saddle node continuation  " begin
    for use_hookstep in [false, true], use_nkroots in [true, false]
        # construct problem
        x0 = sqrt.([5.0])
        p0 = -5.0
        xs = Float64[]
        ps = Float64[]

        # keep track of continuation state using callback
        function mycallback(x, p)
            push!(xs, x[1])
            push!(ps, p)
            return false
        end

        # continuation options
        opts = COpts(ds_init         = 0.1,
                     res_tol         = 1e-12,
                     callback        = mycallback,
                     state_func      = u->u[1],
                     step_method     = AdaptiveStepSize(),
                     verbose         = false,
                     use_hookstep    = use_hookstep,
                     use_nkroots     = use_nkroots
                     )

        # perform continuation
        continuation!(x0, p0, (-5, 1), G, Gx([1.0]), [1.0], opts; direction=Forward())

        # check continuation curve
        @test norm(xs[1:argmax(ps)-1]   - sqrt.(.-ps[1:argmax(ps)-1]), Inf)   < 1e-12
        @test norm(xs[argmax(ps)+1:end] + sqrt.(.-ps[argmax(ps)+1:end]), Inf) < 1e-12
    end
end

@testset "Direction arguments       " begin
    @test_throws "use Forward()" continuation!([1.0], -1.0, (-5, 1), G, Gx([1.0]), [1.0];
                                               direction=:forward)
    @test_throws "use Backward()" continuation!([1.0], -1.0, (-5, 1), G, Gx([1.0]), [1.0];
                                                direction=:backward)
    @test_throws "must be a ContinuationDirection" continuation!([1.0], -1.0, (-5, 1), G,
                                                                 Gx([1.0]), [1.0]; direction=1)
end

@testset "Bidirectional continuation" begin
    p0 = -2.0
    for use_nkroots in (false, true)
        # three-argument callback, recording the direction of each point
        pts = Tuple{Float64, Float64, ContinuationDirection}[]
        opts = COpts(; ds_init     = 0.1,
                       res_tol     = 1e-12,
                       step_method = AdaptiveStepSize(),
                       use_nkroots,
                       callback    = (x, p, dir) -> (push!(pts, (x[1], p, dir)); false))
        x0  = [sqrt(-p0)]
        out = continuation!(x0, p0, (-5, 1), G, Gx([1.0]), [1.0], opts; direction=Bidirectional())

        fwd = filter(t -> t[3] isa Forward,  pts)
        bwd = filter(t -> t[3] isa Backward, pts)
        @test length(fwd) + length(bwd) == length(pts)

        # the starting point is reported once, as the first forward point
        @test count(t -> t[2] == p0, pts) == 1 && pts[1][2] == p0

        # forward: up the upper branch to the fold at p = 0, then down the lower branch
        ifold = argmax(map(t -> t[2], fwd))
        @test -0.1 < fwd[ifold][2] <= 0
        @test all(t -> abs(t[1] - sqrt(-t[2])) < 1e-12, fwd[1:ifold-1])
        @test all(t -> abs(t[1] + sqrt(-t[2])) < 1e-12, fwd[ifold+1:end])

        # backward: down the upper branch
        @test all(t -> abs(t[1] - sqrt(-t[2])) < 1e-12, bwd)
        @test issorted(map(t -> t[2], bwd); rev=true)

        # both branches end below the range, and u holds the end of the backward branch
        @test out.forward[2] < -5 && out.backward[2] < -5
        @test out.forward[1][1] < 0 < out.backward[1][1]
        @test x0 == out.backward[1] && x0[1] ≈ sqrt(-out.backward[2])
    end

    # a callback that returns true ends only its own branch
    dirs = ContinuationDirection[]
    nfwd = Ref(0)
    stop(x, p, dir) = (push!(dirs, dir); dir isa Forward && (nfwd[] += 1) >= 3)
    opts = COpts(; ds_init=0.1, res_tol=1e-12, callback=stop)
    out = continuation!([sqrt(-p0)], p0, (-5, 1), G, Gx([1.0]), [1.0], opts;
                        direction=Bidirectional())
    @test count(d -> d isa Forward, dirs) == 3
    @test count(d -> d isa Backward, dirs) > 3 && out.backward[2] < -5

    # a two-argument callback is still accepted
    ps   = Float64[]
    opts = COpts(; ds_init=0.1, res_tol=1e-12, callback=(x, p) -> (push!(ps, p); false))
    continuation!([sqrt(-p0)], p0, (-5, 1), G, Gx([1.0]), [1.0], opts; direction=Bidirectional())
    @test count(==(p0), ps) == 1 && maximum(ps) > -0.1 && minimum(ps) < -5
end

@testset "Step control              " begin
    x0(p) = [sqrt(-p)]

    # the shrink rule of an adaptive step must be reachable
    @test_throws "upper_bound = 5 must be smaller than correct_maxiter = 5" continuation!(
        x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0],
        COpts(; step_method=AdaptiveStepSize(upper_bound=5), correct_maxiter=5))
    @test_throws "0 < ds_min <= ds_init <= ds_max" continuation!(
        x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0], COpts(; ds_init=1.0, ds_max=0.5))

    # a correction that cannot converge is detected and never reported, by both correctors
    for use_nkroots in (false, true)
        ps   = Float64[]
        opts = COpts(; ds_init=0.1, res_tol=1e-300, correct_maxiter=1, use_nkroots,
                       callback=(x, p) -> (push!(ps, p); false))
        @test_throws "step rejected with the constant step size" continuation!(
            x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0], opts)
        @test ps == [-2.0]
    end

    # an adaptive step is halved down to ds_min before it gives up
    io   = IOBuffer()
    opts = COpts(; ds_init=0.1, res_tol=1e-300, correct_maxiter=1, verbose=true, io,
                   step_method=AdaptiveStepSize(lower_bound=0, upper_bound=0))
    @test_throws "below ds_min" continuation!(x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0], opts)
    @test count("step rejected", String(take!(io))) == ceil(Int, log2(1e6))

    # a large step is cut back where the branch turns, and the fold is passed
    for use_nkroots in (false, true)
        pts  = Tuple{Float64, Float64}[]
        io   = IOBuffer()
        opts = COpts(; ds_init=1.5, res_tol=1e-12, verbose=true, io, use_nkroots,
                       step_method=AdaptiveStepSize(),
                       callback=(x, p) -> (push!(pts, (x[1], p)); false))
        continuation!(x0(-5.0), -5.0, (-5, 1), G, Gx([1.0]), [1.0], opts)
        @test occursin("turning angle", String(take!(io)))
        @test all(t -> abs(t[1]^2 + t[2]) < 1e-12, pts)
        @test pts[end][1] < 0 && pts[end][2] < -5

        # the secant to each point is within max_angle of the tangent at the point before
        for k in 1:length(pts)-1
            (xa, pa), (xb, pb) = pts[k], pts[k+1]
            τ   = [1.0, -2xa]
            sec = [xb - xa, pb - pa]
            @test abs(dot(τ, sec))/(norm(τ)*norm(sec)) >= cos(π/12) - 1e-6
        end
    end

    # a branch ends after max_steps points
    ps   = Float64[]
    opts = COpts(; ds_init=0.1, res_tol=1e-12, max_steps=3, callback=(x, p) -> (push!(ps, p); false))
    continuation!(x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0], opts)
    @test length(ps) == 4
end
