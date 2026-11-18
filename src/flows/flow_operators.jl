# Flow propagators from which the operators of a multiple-shooting continuation are built.

"""
    FlowOperators(G, L, F, set_param!; S=nothing, dS=nothing, Lp=nothing,
                  δp=1e-6, ϵT=1e-6, fd_order=2, row_order=:ashtari)

The flow propagators of a dynamical system, following the interface of Flows.jl, from
which `continuation!` builds the residual, Jacobian and parameter derivative of the
multiple-shooting problem for a periodic orbit (no shift) or a relative periodic orbit
(with shift).

# Arguments
- `G`: nonlinear flow. `G(x, (0, t))` advances `x` in place by `t`.
- `L`: linearised flow. `L(Flows.couple(x, y), (0, t))` advances the base state `x` and
  the perturbation `y` in place.
- `F`: right-hand side of the governing equations. `F(out, x)` overwrites `out` with the
  time derivative at `x` and returns `out`. It fixes the temporal phase of the orbit through the
  condition ⟨f(x₁), δx₁⟩ = 0, so it need not follow changes of the parameter.
- `set_param!`: `set_param!(op, p)` sets the parameter of the operator `op`, one of the
  copies of `G`, `L` or `Lp`, to `p`, by mutating it.

# Keyword arguments
- `S`, `dS`: spatial shift `S(x, s)`, which shifts `x` by `s` in place, and its generator
  `dS(out, x)`, which overwrites and returns `out` with the derivative of `S(x, s)` with respect to `s` at `s = 0`. Pass both for
  a relative periodic orbit and neither for a periodic orbit.
- `Lp`: linearised flow forced by the derivative of the right-hand side with respect to
  the parameter, called as `L`. Started from a zero perturbation, it gives the exact
  derivative of the flow with respect to the parameter. Without it, that derivative is
  a forward finite difference with step `δp`.
- `δp`: step of the finite difference in the parameter.
- `ϵT`, `fd_order`: time step and order (`1`, forward, or `2`, centred) of the finite
  difference that gives the derivative of the end point of a segment with respect to its
  duration.
- `row_order`: arrangement of the rows of the shooting residual and Jacobian, `:ashtari`
  or `:regular`, as in NKSearch.jl.

The residual and Jacobian are those of `NKSearch.IterSolCache`, with the sign of the
residual reversed to match `continuation!`. The dynamics must be autonomous: every segment
is integrated from time zero.
"""
struct FlowOperators{GT, LT, FT, SPT, ST, DST, LPT, OT<:NKSearch.Options}
             G::GT
             L::LT
             F::FT
    set_param!::SPT
             S::ST
            dS::DST
            Lp::LPT
            δp::Float64
        nkopts::OT           # options of NKSearch.IterSolCache
end

function FlowOperators(G, L, F, set_param!; S=nothing, dS=nothing, Lp=nothing,
                       δp::Real=1e-6, ϵT::Real=1e-6, fd_order::Integer=2,
                       row_order::Symbol=:ashtari)
    (S === nothing) == (dS === nothing) ||
        throw(ArgumentError("pass both the shift `S` and its generator `dS`, or neither"))
    δp > 0 || throw(ArgumentError("the parameter step δp must be positive, got $δp"))
    ϵT > 0 || throw(ArgumentError("the time step ϵT must be positive, got $ϵT"))
    fd_order in (1, 2) || throw(ArgumentError("fd_order must be 1 or 2, got $fd_order"))
    row_order in (:ashtari, :regular) ||
        throw(ArgumentError("row_order must be :ashtari or :regular, got :$row_order"))
    nkopts = NKSearch.Options(; ϵ=ϵT, fd_order, row_order, verbose=false)
    return FlowOperators(G, L, F, set_param!, S, dS, Lp, Float64(δp), nkopts)
end

hasshift(ops::FlowOperators) = ops.S !== nothing
