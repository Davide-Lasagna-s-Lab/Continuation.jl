# Code for the interface of the augmented linear system to solve for each
# continuation step.

struct CSystem{X, T, O, U}
          x::CState{X, T}
         xs::CState{X, T}
    xs_prev::CState{X, T}
         xp::CState{X, T}
         Gu::O
         Gp::X
    update!::U
        tmp::X

    function CSystem(x::CState{X, T},
                    xs::CState{X, T},
               xs_prev::CState{X, T},
                    xp::CState{X, T},
                    Gu::O,
                    Gp::X,
               update!::U) where {X, T, O, U}
        update!(Gu, x.u, x.p)
        update!(Gp, x.u, x.p)
        new{X, T, O, U}(x, xs, xs_prev, xp, Gu, Gp, update!, zero(x.u))
    end
end

function NKRoots.update!(sys::CSystem)
    # update linear operators
    sys.update!(sys.Gu, sys.x.u, sys.x.p)
    sys.update!(sys.Gp, sys.x.u, sys.x.p)
end

Base.:*(sys::CSystem, δx::CState) = mul!(similar(δx), sys, δx)
function LinearAlgebra.mul!(out::CState{X, T},
                            sys::CSystem{X, T},
                             δx::CState{X, T}) where {X, T}
    # aliases
    xs  = sys.xs
    Gu  = sys.Gu
    Gp  = sys.Gp
    tmp = sys.tmp

    # compute linearised recurrence condition
    mul!(tmp, Gu, δx.u)
    out.u .= tmp
    tmp .= Gp.*δx.p
    out.u .+= tmp

    # compute normality condition
    out.p = dot(xs, δx)

    return out
end
