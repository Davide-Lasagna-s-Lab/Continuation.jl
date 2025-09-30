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
        update!(Gu, x.u, x.p)
        update!(Gp, x.u, x.p)
        new{X, T, O}(x, xs, xs_prev, xp, Gu, Gp)
    end
end

function NKRoots.update!(sys::CSystem)
    # update linear operators
    update!(sys.Gu, sys.x.u, sys.x.p)
    update!(sys.Gp, sys.x.u, sys.x.p)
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
