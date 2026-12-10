# Hopf normal form, ẋ = μx − y − x r², ẏ = x + μy − y r², whose periodic orbit for μ > 0
# is the circle of radius √μ, traversed in a period of 2π. It is symmetric under rotation.
mutable struct Hopf
    μ::Float64
end

function (h::Hopf)(t, x, dxdt)
    r² = x[1]^2 + x[2]^2
    dxdt[1] = h.μ*x[1] - x[2] - x[1]*r²
    dxdt[2] = x[1] + h.μ*x[2] - x[2]*r²
    return dxdt
end

# linearised equations, forced by ∂f/∂μ = x when `forced`
mutable struct HopfLin
         μ::Float64
    forced::Bool
end

function (h::HopfLin)(t, x, dxdt, v, dvdt)
    r² = x[1]^2 + x[2]^2
    dvdt[1] = (h.μ - r² - 2x[1]^2)*v[1] + (-1 - 2x[1]*x[2])*v[2]
    dvdt[2] = (1 - 2x[1]*x[2])*v[1] + (h.μ - r² - 2x[2]^2)*v[2]
    if h.forced
        dvdt[1] += x[1]
        dvdt[2] += x[2]
    end
    return dvdt
end

Flows.set_param!(h::Hopf, μ) = (h.μ = μ; h)
Flows.set_param!(h::HopfLin, μ) = (h.μ = μ; h)

hopf_rotate!(x, s) = (c = cos(s); sn = sin(s); x .= (c*x[1] - sn*x[2], sn*x[1] + c*x[2]); x)
hopf_generator!(out, x) = (out .= (-x[2], x[1]); out)

# the propagators and keyword arguments of the flow method of `continuation!`
function hopf_flows(μ; Δt=1e-3, shift=false, exact=false, kwargs...)
    G  = Flows.flow(Hopf(μ), Flows.RK4(zeros(2)), Flows.TimeStepConstant(Δt))
    lin(forced) = Flows.flow(Flows.couple(Hopf(μ), HopfLin(μ, forced)),
                             Flows.RK4(Flows.couple(zeros(2), zeros(2))),
                             Flows.TimeStepConstant(Δt))
    F(out, x) = Hopf(μ)(0, x, out)
    kw = (; S  = shift ? hopf_rotate!   : nothing,
            dS = shift ? hopf_generator! : nothing,
            Lp = exact ? lin(true) : nothing, kwargs...)
    return (G, lin(false), F), kw
end

# the same, as the operators of the multiple-shooting problem
function hopf_operators(μ; kwargs...)
    (G, L, F), kw = hopf_flows(μ; kwargs...)
    return Continuation.FlowOperators(G, L, F; kw...)
end

@testset "Flow operators: arguments " begin
    @test_throws "pass both the shift `S` and its generator `dS`, or neither" Continuation.FlowOperators(
        nothing, nothing, nothing; S=hopf_rotate!)
    (G, L, F), _ = hopf_flows(0.5)
    @test_throws "pass both the shift `S` and its generator `dS`, or neither" continuation!(
        MVector((randn(2),), 1.0), 0.5, (0.4, 2.0), G, L, F; S=hopf_rotate!)
    u = MVector((randn(2),), 1.0)
    @test_throws "F must be the right-hand side of the equations" continuation!(
        u, 0.5, (0.4, 2.0), G, L, copy(u))
    @test_throws "must be given" Continuation.shooting_operators(
        MVector((randn(2),), 1.0, 0.1), 0.5, hopf_operators(0.5))
    @test_throws "the state must have a shift" Continuation.shooting_operators(
        MVector((randn(2),), 1.0), 0.5, hopf_operators(0.5; shift=true))
end

_same(a, b) = a.d == b.d && all(a.x .== b.x)

@testset "Shooting Jacobian         " begin
    for shift in (false, true), row_order in (:ashtari, :regular)
        p  = 0.7
        u  = shift ? MVector((randn(2), randn(2), randn(2)), 2.0, 0.3) :
                     MVector((randn(2), randn(2), randn(2)), 2.0)
        R, J, Gp = Continuation.shooting_operators(u, p, hopf_operators(p; shift, row_order))

        # Jacobian against a finite difference of the residual
        δu = MVector(ntuple(_ -> randn(2), 3), randn(), randn())
        shift || (δu = MVector(δu.x, δu.d[1]))
        ε  = 1e-6
        R0 = copy(R(u, p))
        up = copy(u); up .= u .+ ε.*δu
        fd = copy(R0); fd .= (R(up, p) .- R0)./ε
        Jδu = J*δu
        for i in 1:3
            @test norm(Jδu.x[i] - fd.x[i]) < 1e-4*norm(fd.x[i])
        end
        # temporal phase condition
        @test Jδu.d[1] ≈ dot(Hopf(p)(0, u.x[1], zeros(2)), δu.x[1])

        # evaluating the residual elsewhere leaves the linearisation unchanged
        @test _same(J*δu, Jδu)

        # parameter derivative, finite difference against exact
        _, _, Gp_exact = Continuation.shooting_operators(u, p,
                             hopf_operators(p; shift, row_order, exact=true))
        for i in 1:3
            @test norm(Gp.x[i] - Gp_exact.x[i]) < 1e-4*norm(Gp_exact.x[i])
        end
        @test Gp.d == Gp_exact.d == ntuple(_ -> 0.0, shift ? 2 : 1)
    end
end

# whether every entry of the seeds and of the period and shift of `v` is NaN, or none is
_allnan(v)  = all(x -> all(isnan, x), v.x) && all(isnan, v.d)
_nonenan(v) = !any(x -> any(isnan, x), v.x) && !any(isnan, v.d)

@testset "Non-positive period       " begin
    for shift in (false, true), T in (-0.5, 0.0)
        p  = 0.7
        seeds() = (randn(2), randn(2), randn(2))
        u  = shift ? MVector(seeds(), 2.0, 0.3) : MVector(seeds(), 2.0)
        R, J, Gp = Continuation.shooting_operators(u, p, hopf_operators(p; shift))
        R_good = copy(R(u, p))

        # a correction can take the period through zero: the residual and the parameter
        # derivative there are NaN, and nothing is integrated
        ubad = copy(u); ubad.d = Base.setindex(ubad.d, T, 1)
        @test _allnan(R(ubad, p))
        Continuation.update!(J, ubad, p)
        @test _allnan(Gp)

        # the next evaluation at a point with a positive period integrates again
        @test _same(R(u, p), R_good)
        Continuation.update!(J, u, p)
        @test _nonenan(Gp)
    end
end

@testset "Hopf orbit continuation   " begin
    for exact in (false, true), use_hookstep in (false, true)
        μ0 = 0.5
        u  = MVector(([sqrt(μ0), 0.0], [-sqrt(μ0), 0.0]), 2π)
        μs, rs, Ts = Float64[], Float64[], Float64[]
        opts = COpts(; ds_init       = 0.1,
                       res_tol       = 1e-11,
                       gmres_rtol    = 1e-12,
                       gmres_maxiter = 10,
                       use_hookstep,
                       callback      = (u, μ) -> (push!(μs, μ); push!(rs, norm(u.x[1]));
                                                  push!(Ts, u.d[1]); false))
        (G, L, F), kw = hopf_flows(μ0; exact)
        continuation!(u, μ0, (0.4, 2.0), G, L, F, opts; kw...)

        @test length(μs) > 10 && μs[end] ≈ 2.0
        @test maximum(abs, rs .- sqrt.(μs)) < 1e-7
        @test maximum(abs, Ts .- 2π) < 1e-7
    end
end

@testset "Hopf bidirectional        " begin
    μ0 = 1.0
    u  = MVector(([1.0, 0.0], [-1.0, 0.0]), 2π)
    μs, rs, Ts = Float64[], Float64[], Float64[]
    opts = COpts(; ds_init       = 0.1,
                   res_tol       = 1e-11,
                   gmres_rtol    = 1e-12,
                   gmres_maxiter = 10,
                   callback      = (u, μ) -> (push!(μs, μ); push!(rs, norm(u.x[1]));
                                              push!(Ts, u.d[1]); false))
    (G, L, F), kw = hopf_flows(μ0)
    out = continuation!(u, μ0, (0.4, 2.0), G, L, F, opts; direction=Bidirectional(), kw...)

    @test out.forward[2] ≈ 2.0 && out.backward[2] ≈ 0.4
    @test maximum(abs, rs .- sqrt.(μs)) < 1e-7
    @test maximum(abs, Ts .- 2π) < 1e-7
end
