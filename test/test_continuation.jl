@testset "Saddle node continuation  " begin
    for globalisation in (:none, :hookstep)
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
                     nkroots_opts    = (; globalisation, Δ=1.0)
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
    for globalisation in (:none, :hookstep)
        # three-argument callback, recording the direction of each point
        pts = Tuple{Float64, Float64, ContinuationDirection}[]
        opts = COpts(; ds_init     = 0.1,
                       res_tol     = 1e-12,
                       step_method = AdaptiveStepSize(),
                       nkroots_opts=(; globalisation, Δ=1.0),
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

        # both branches end on the boundary, and u holds the end of the backward branch
        @test out.forward[2] ≈ -5 && out.backward[2] ≈ -5
        @test out.forward[1][1] ≈ -sqrt(5) && out.backward[1][1] ≈ sqrt(5)
        @test all(t -> -5 - 1e-12 <= t[2] <= 1, pts)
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
    @test count(d -> d isa Backward, dirs) > 3 && out.backward[2] ≈ -5

    # a two-argument callback is still accepted
    ps   = Float64[]
    opts = COpts(; ds_init=0.1, res_tol=1e-12, callback=(x, p) -> (push!(ps, p); false))
    continuation!([sqrt(-p0)], p0, (-5, 1), G, Gx([1.0]), [1.0], opts; direction=Bidirectional())
    @test count(==(p0), ps) == 1 && maximum(ps) > -0.1 && minimum(ps) ≈ -5
end

@testset "Step control              " begin
    x0(p) = [sqrt(-p)]

    # the shrink rule of an adaptive step must be reachable
    @test_throws "upper_bound = 5 must be smaller than correct_maxiter = 5" continuation!(
        x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0],
        COpts(; step_method=AdaptiveStepSize(upper_bound=5), correct_maxiter=5))
    @test_throws "0 < ds_min <= ds_init <= ds_max" continuation!(
        x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0], COpts(; ds_init=1.0, ds_max=0.5))

    # a correction that cannot converge is detected and never reported, with and without
    # the hookstep
    for globalisation in (:none, :hookstep)
        ps   = Float64[]
        opts = COpts(; ds_init=0.1, res_tol=1e-300, correct_maxiter=1, nkroots_opts=(; globalisation, Δ=1.0),
                       callback=(x, p) -> (push!(ps, p); false))
        @test_throws "step rejected with the constant step size" continuation!(
            x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0], opts)
        @test ps == [-2.0]
    end

    # an adaptive step is halved down to ds_min before it gives up
    opts = COpts(; ds_init=0.1, res_tol=1e-300, correct_maxiter=1, verbosity=1,
                   step_method=AdaptiveStepSize(lower_bound=0, upper_bound=0))
    out = capture_stdout() do
        @test_throws "below ds_min" continuation!(x0(-2.0), -2.0, (-5, 1), G, Gx([1.0]), [1.0], opts)
    end
    @test count("step rejected", out) == ceil(Int, log2(1e6))

    # a large step is cut back where the branch turns, and the fold is passed
    for globalisation in (:none, :hookstep)
        pts  = Tuple{Float64, Float64}[]
        opts = COpts(; ds_init=1.5, res_tol=1e-12, verbosity=1, nkroots_opts=(; globalisation, Δ=1.0),
                       step_method=AdaptiveStepSize(),
                       callback=(x, p) -> (push!(pts, (x[1], p)); false))
        out = capture_stdout(() -> continuation!(x0(-5.0), -5.0, (-5, 1), G, Gx([1.0]), [1.0], opts))
        @test occursin("turning angle", out)
        @test all(t -> abs(t[1]^2 + t[2]) < 1e-12, pts)
        @test pts[end][1] < 0 && pts[end][2] ≈ -5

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

# linear branch u = p⋅D⁻¹c in ℝⁿ: G(u, p) = D u − p⋅c, Gu = D and Gp = −c, with D diagonal.
# The distinct entries of D keep the Krylov space of the tangent solve from containing its
# solution after a few iterations.
struct LinearBranch
    d::Vector{Float64}
end
Base.:*(J::LinearBranch, δx::Vector{Float64}) = J.d.*δx
LinearAlgebra.mul!(out::Vector{Float64}, J::LinearBranch, δx::Vector{Float64}) = (out .= J.d.*δx; out)
# Gu and Gp are constant
Continuation.update_linearisation!(::LinearBranch, Gp, u, p) = nothing

@testset "Arclength norms           " begin
    a = Continuation.CState([1.0, 2.0], 3.0)
    b = Continuation.CState([4.0, 5.0], 6.0)
    @test Continuation._adot(UnweightedArclength(), a, b) == dot(a, b)
    @test Continuation._adot(WeightedArclength(0.25), a, b) ≈ 0.25*14 + 0.75*18
    @test Continuation._anorm(WeightedArclength(0.25), a) ≈ sqrt(0.25*5 + 0.75*9)
    @test_throws "θ must lie in (0, 1)" WeightedArclength(0)
    @test_throws "θ must lie in (0, 1)" WeightedArclength(1)

    # the border row of the linear system and the normality residual use the norm
    w  = WeightedArclength(0.3)
    x  = Continuation.CState(randn(1), randn())
    xs = zero(x); xs.u[1] = randn(); xs.p = randn()
    xp = zero(x); xp.u[1] = randn(); xp.p = randn()
    L  = Continuation.CSystem(x, xs, zero(x), xp, Gx(zeros(1)), randn(1), w)
    δx = zero(x); δx.u[1] = randn(); δx.p = randn()
    @test (L*δx).p ≈ Continuation._adot(w, xs, δx)
    F  = Continuation.CResidual(xs, xp, G, w)
    tmp = zero(x); tmp .= x .- xp
    @test F(x).p ≈ Continuation._adot(w, tmp, xs)

    # the prediction is ds away in the norm
    xs.u .= 0; xs.p = 1
    Continuation.predict!(L, zero(x), 0.3, COpts())
    tmp .= xp .- x
    @test Continuation._anorm(w, tmp) ≈ 0.3

    # parameter step along u = p⋅D⁻¹c with a constant step ds
    n, ds = 1000, 0.1
    d = 1 .+ (1:n)./n
    c = fill(2.0, n)
    a = c./d
    for (arclength, dp) in ((UnweightedArclength(),   ds/sqrt(dot(a, a) + 1)),
                            (WeightedArclength(0.5), ds/sqrt(0.5*dot(a, a) + 0.5)))
        ps   = Float64[]
        opts = COpts(; ds_init=ds, res_tol=1e-10, max_steps=5, arclength,
                       nkroots_opts=(; globalisation=:none, krylov_tol=1e-12, krylov_dim=100),
                       callback=(u, p) -> (push!(ps, p); false))
        continuation!(zeros(n), 0.0, (-1, 1), (u, p) -> d.*u .- p.*c, LinearBranch(d),
                      -c, opts)
        @test length(ps) == 6 && all(δ -> abs(δ - dp) < 1e-10, diff(ps))
    end

    # the saddle node with a weighted norm
    xs_, ps_ = Float64[], Float64[]
    opts = COpts(; ds_init=0.1, res_tol=1e-12, step_method=AdaptiveStepSize(),
                   arclength=WeightedArclength(0.5),
                   callback=(x, p) -> (push!(xs_, x[1]); push!(ps_, p); false))
    continuation!([sqrt(2.0)], -2.0, (-5, 1), G, Gx([1.0]), [1.0], opts)
    @test maximum(abs, xs_.^2 .+ ps_) < 1e-12 && maximum(ps_) > -0.1 && ps_[end] ≈ -5
end

@testset "Ending on the boundary    " begin
    # forward from p = -2 up the upper branch to the boundary p = -1
    pts  = Tuple{Float64, Float64}[]
    opts = COpts(; ds_init=0.3, res_tol=1e-12, step_method=AdaptiveStepSize(),
                   callback=(x, p) -> (push!(pts, (x[1], p)); false))
    u, p = continuation!([sqrt(2.0)], -2.0, (-5, -1), G, Gx([1.0]), [1.0], opts)
    @test isapprox(p, -1; atol=1e-12)
    @test isapprox(u[1], 1; atol=1e-10)
    @test pts[end] == (u[1], p) && all(t -> -5 <= t[2] <= -1 + 1e-12, pts)

    # a start outside the range
    @test_throws "lies outside the range" continuation!([1.0], -0.5, (-5, -1), G, Gx([1.0]), [1.0], opts)

    # a correction onto the boundary that fails ends the branch inside, with a warning
    Gnan(x, p) = p == -1.0 ? NaN : G(x, p)
    ps   = Float64[]
    opts = COpts(; ds_init=0.3, res_tol=1e-12, step_method=AdaptiveStepSize(),
                   callback=(x, p) -> (push!(ps, p); false))
    u, p = @test_logs (:warn, r"boundary p = -1.0") continuation!(
        [sqrt(2.0)], -2.0, (-5, -1), Gnan, Gx([1.0]), [1.0], opts)
    @test p < -1 && p == ps[end] && u[1] ≈ sqrt(-p)
end

@testset "Verbosity                 " begin
    x0(p) = [sqrt(-p)]
    run(verbosity; printevery=1) = capture_stdout() do
        opts = COpts(; ds_init=0.1, res_tol=1e-12, verbosity, printevery)
        continuation!(x0(-2.0), -2.0, (-5, -1), G, Gx([1.0]), [1.0], opts)
    end
    # the status lines of the steps, which start with the parameter value
    status(out) = filter(l -> occursin(r"^\| [ -]\d", l), split(out, '\n'))

    @test run(0) == ""

    out1 = run(1)
    n    = length(status(out1))
    @test occursin("Direction: Forward", out1) && occursin("|     p     |", out1)
    @test n > 3
    @test !occursin("Jacobian products", out1) && !occursin("prediction", out1) && !occursin("GMRES It.", out1)

    # printevery thins the status lines at verbosity 1 only, after the starting point's
    @test length(status(run(1; printevery=2))) == 1 + (n - 1) ÷ 2
    out2 = run(2; printevery=2)
    @test status(out2) == status(out1)
    @test !occursin("GMRES It.", out2)
    # each step reports its prediction, and then the NKRoots table of its correction: one
    # for each status line after the starting point's, and one more for the correction
    # onto the boundary p = -1 that ends the branch
    @test occursin(r"\n  ✓ prediction converged: \d+ GMRES iterations, rel. res = \S+\n╭", out2)
    @test count("prediction converged", out2) == n - 1
    @test count("Jacobian products", out2) == n

    out3 = run(3)
    @test status(out3) == status(out1)
    # the prediction's line follows its GMRES table
    @test occursin(r"\d+  \| \S+\n  ✓ prediction converged: \d+ GMRES", out3)

    # a tangent solve stopped by predict_maxiter is marked, with the relative residual it
    # reached
    out_max = capture_stdout() do
        opts = COpts(; ds_init=0.1, res_tol=1e-12, verbosity=2, predict_maxiter=1, max_steps=3)
        continuation!(x0(-2.0), -2.0, (-5, -1), G, Gx([1.0]), [1.0], opts)
    end
    @test occursin(r"\n  ✗ prediction maxiter reached: 1 GMRES iterations, rel. res = \S+\n╭", out_max)
    @test count("Jacobian products", out3) == n

    for v in (-1, 4)
        @test_throws "verbosity must be 0, 1, 2 or 3, got $v" continuation!(
            x0(-2.0), -2.0, (-5, -1), G, Gx([1.0]), [1.0], COpts(; verbosity=v))
    end
end
