# Residual, Jacobian and parameter derivative of the multiple-shooting problem of a
# (relative) periodic orbit, built from flow propagators on NKSearch.IterSolCache.
#
# For seeds x₁, …, x_N, period T and, for a relative periodic orbit, shift s, segment i
# runs for τ = T/N and the residual is
#
#     Rᵢ = ϕ_τ(xᵢ) − xᵢ₊₁,   i < N,
#     R_N = S(ϕ_τ(x_N), s) − x₁,
#
# with the phase conditions ⟨f(x₁), δx₁⟩ = 0 and, with a shift, ⟨dS(x₁), δx₁⟩ = 0 on the
# correction. Their residual is zero. Row i of the residual is stored in seed
# `_row(i, N, row_order)` of an `MVector`.

_row(i, N, row_order) = row_order === :ashtari ? i % N + 1 : i

_same_point(a::MVector{X, N, NS}, b::MVector{X, N, NS}) where {X, N, NS} =
    a.d == b.d && all(i -> a.x[i] == b.x[i], 1:N)

# Integrations at the point (u, p) of the last evaluation of the residual, which the
# Jacobian copies when it is linearised about the same point, so that a Newton step that
# evaluates both integrates each segment only once.
mutable struct ShootingCache{X, N, NS, OPS<:FlowOperators, IC, LPS}
      ops::OPS
      isc::IC                       # NKSearch.IterSolCache; isc.z0 is the point (u)
      Lps::LPS                      # one copy of the forced linearised flow per segment, or nothing
        p::Float64
    valid::Bool                     # whether isc and p hold an evaluation
      res::MVector{X, N, NS}        # the residual at (u, p)
end

# Whether the period of `u` is positive, so that its segments can be integrated. A
# correction that diverges can take the period through zero.
_positive_period(u::MVector) = u.d[1] > 0

# Integrate every segment at (u, p), unless that is the point of the last evaluation. At a
# point whose period is not positive the residual is NaN in every entry and nothing is
# integrated, so that a correction reaching such a point does not converge.
function _evaluate!(c::ShootingCache{X, N, NS}, u::MVector{X, N, NS}, p::Real) where {X, N, NS}
    c.valid && c.p == p && _same_point(c.isc.z0, u) && return c
    c.valid = false
    if !_positive_period(u)
        c.res .= NaN .* c.res
        return c
    end
    for G in c.isc.Gs
        Flows.set_param!(G, p)
    end
    NKSearch.update!(c.isc, c.res, u, c.ops.nkopts)
    c.res .= .-c.res
    c.p     = p
    c.valid = true
    return c
end

"""
    ShootingResidual

The residual of the multiple-shooting problem, the argument `G` of `continuation!`.
`R(u, p)` returns the residual at `(u, p)`, held by the cache.
"""
struct ShootingResidual{C<:ShootingCache}
    cache::C
end

(R::ShootingResidual)(u::MVector, p::Real) = _evaluate!(R.cache, u, p).res

"""
    ShootingJacobian

The Jacobian of the multiple-shooting residual with respect to the state, the argument
`Gu` of `continuation!`. `update!(J, u, p)` linearises about `(u, p)` and also fills
the derivative `J.Gp` of the residual with respect to the parameter. The linearisation
is held by an `NKSearch.IterSolCache` of its own, so evaluating the residual at other
points, as a line search does, leaves it unchanged.
"""
struct ShootingJacobian{X, N, NS, C<:ShootingCache{X, N, NS}, IC}
    cache::C
      isc::IC                       # NKSearch.IterSolCache linearised about the base point
      tmp::NTuple{N, X}
       Gp::MVector{X, N, NS}        # derivative of the residual with respect to the parameter
end

function NKRoots.update!(J::ShootingJacobian{X, N, NS}, u::MVector{X, N, NS}, p::Real) where {X, N, NS}
    c   = _evaluate!(J.cache, u, p)
    # at a point whose period is not positive the residual is NaN and the point is
    # rejected, so the linearisation about it is never used: only Gp is set, to NaN
    if !_positive_period(u)
        J.Gp .= NaN .* J.Gp
        return J
    end
    ops = c.ops
    a, b = c.isc, J.isc
    ro  = ops.nkopts.row_order
    τ   = u.d[1]/N

    # base point and derivatives with respect to the segment duration
    b.z0 .= a.z0
    for i in 1:N
        b.xT[i]    .= a.xT[i]
        b.dxTdT[i] .= a.dxTdT[i]
    end

    # derivative of the residual with respect to the parameter
    Gp = J.Gp
    @sync for i in 1:N
        Threads.@spawn begin
            Flows.set_param!(b.Ls[i], p)
            gp = Gp.x[_row(i, N, ro)]
            J.tmp[i] .= u.x[i]
            if ops.Lp === nothing
                Flows.set_param!(a.Gs[i], p + ops.δp)
                a.Gs[i](J.tmp[i], (0, τ))
                Flows.set_param!(a.Gs[i], p)
                NS == 2 && i == N && ops.S(J.tmp[i], u.d[2])
                gp .= (J.tmp[i] .- a.xT[i])./ops.δp
            else
                Flows.set_param!(c.Lps[i], p)
                gp .= 0
                c.Lps[i](Flows.couple(J.tmp[i], gp), (0, τ))
                NS == 2 && i == N && ops.S(gp, u.d[2])
            end
        end
    end
    Gp.d = ntuple(_ -> 0.0, Val(NS))

    return J
end

# `J` fills `Gp` when it is linearised, so the separate update of `Gp` is not needed.
function update_linearisation!(J::ShootingJacobian, Gp, u, p)
    Gp === J.Gp || throw(ArgumentError(
        "the parameter derivative must be the one returned with the Jacobian by `shooting_operators`"))
    update!(J, u, p)
    return nothing
end

Base.:*(J::ShootingJacobian, δu::MVector) = mul!(similar(δu), J, δu)
LinearAlgebra.mul!(out::MVector, J::ShootingJacobian, δu::MVector) = mul!(out, J.isc, δu)

"""
    shooting_operators(u::MVector, p::Real, ops::FlowOperators) -> (G, Gu, Gp)

The residual `G`, its Jacobian `Gu` with respect to the state and its derivative `Gp`
with respect to the parameter, of the multiple-shooting problem built from the flow
propagators `ops`, linearised about `(u, p)`. These are the arguments of the generic
method of [`continuation!`](@ref).
"""
function shooting_operators(u::MVector{X, N, NS}, p::Real, ops::FlowOperators) where {X, N, NS}
    NS == 2 && !hasshift(ops) &&
        throw(ArgumentError("the state has a shift, so `S` and `dS` must be given"))
    NS == 1 && hasshift(ops) &&
        throw(ArgumentError("`S` and `dS` are given, so the state must have a shift: MVector(x, T, s)"))

    copies(op) = ntuple(_ -> deepcopy(op), Val(N))
    Gs  = copies(ops.G)
    Ls  = copies(ops.L)
    Lps = ops.Lp === nothing ? nothing : copies(ops.Lp)
    D   = hasshift(ops) ? (ops.F, ops.dS) : (ops.F,)

    # the two caches share the flows: the residual's integrates with `Gs` and the
    # Jacobian's applies `Ls`
    isc_res = NKSearch.IterSolCache(Gs, Ls, ops.S, D, u, ops.nkopts)
    isc_jac = NKSearch.IterSolCache(Gs, Ls, ops.S, D, u, ops.nkopts)

    cache = ShootingCache{X, N, NS, typeof(ops), typeof(isc_res), typeof(Lps)}(
                ops, isc_res, Lps, NaN, false, zero(u))
    J = ShootingJacobian{X, N, NS, typeof(cache), typeof(isc_jac)}(
                cache, isc_jac, map(similar, u.x), zero(u))
    update!(J, u, p)
    return ShootingResidual(cache), J, J.Gp
end
