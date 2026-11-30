# Flow propagators from which the operators of a multiple-shooting continuation are built.

"""
    FlowOperators(G, L, F; S=nothing, dS=nothing, Lp=nothing,
                  δp=1e-6, ϵT=1e-6, fd_order=2, row_order=:ashtari)

The flow propagators and settings from which the flow method of `continuation!` builds the
multiple-shooting problem; the arguments are those of that method, whose docstring describes
them. The constructor checks them.
"""
struct FlowOperators{GT, LT, FT, ST, DST, LPT, OT<:NKSearch.Options}
             G::GT
             L::LT
             F::FT
             S::ST
            dS::DST
            Lp::LPT
            δp::Float64
        nkopts::OT           # options of NKSearch.IterSolCache
end

function FlowOperators(G, L, F; S=nothing, dS=nothing, Lp=nothing,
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
    return FlowOperators(G, L, F, S, dS, Lp, Float64(δp), nkopts)
end

hasshift(ops::FlowOperators) = ops.S !== nothing
