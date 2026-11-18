# Code for the interface of the augmented linear system to solve for each
# continuation step.

struct CSystem{X, T, O}
          x::CState{X, T}
         xs::CState{X, T}
    xs_prev::CState{X, T}
         xp::CState{X, T}
         Gu::O
         Gp::X

    function CSystem(x::CState{X, T},
                    xs::CState{X, T},
               xs_prev::CState{X, T},
                    xp::CState{X, T},
                    Gu::O,
                    Gp::X) where {X, T, O}
        update_linearisation!(Gu, Gp, x.u, x.p)
        new{X, T, O}(x, xs, xs_prev, xp, Gu, Gp)
    end
end

function NKRoots.update!(sys::CSystem)
    # update linear operators
    update_linearisation!(sys.Gu, sys.Gp, sys.x.u, sys.x.p)
end

"""
    update_linearisation!(Gu, Gp, u, p)

Linearise the residual about `(u, p)`: update its Jacobian `Gu` with respect to the state
and its derivative `Gp` with respect to the parameter. The default calls `update!(Gu, u, p)`
and then `update!(Gp, u, p)`. Operators that compute `Gp` together with `Gu` extend this
method instead.
"""
function update_linearisation!(Gu, Gp, u, p)
    update!(Gu, u, p)
    update!(Gp, u, p)
    return nothing
end

Base.:*(sys::CSystem, δx::CState) = mul!(similar(δx), sys, δx)
function LinearAlgebra.mul!(out::CState{X, T},
                            sys::CSystem{X, T},
                             δx::CState{X, T}) where {X, T}
    # aliases
    xs  = sys.xs
    Gu  = sys.Gu
    Gp  = sys.Gp

    # compute linearised recurrence condition
    mul!(out.u, Gu, δx.u)
    out.u .+= Gp.*δx.p

    # compute normality condition
    out.p = dot(xs, δx)

    return out
end
