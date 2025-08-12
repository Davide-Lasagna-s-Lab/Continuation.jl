# Code for the interface of the augmented linear system to solve for each
# continuation step.

struct CSystem{X, T, F, O, U}
         xs::CState{X, T}
          G::F
         Gu::O
         Gp::X
    update!::U
        tmp::X

    function CSystem(      x::CState{X, T},
                           G::F,
                          Gu::O,
                     update!::U) where {X, T, F, O, U}
        new{X, T, F, O, U}(similar(x), G, Gu, similar(x.u), update!, similar(x.u))
    end
end

function update!(sys::CSystem{X, T},
                   b::CState{X, T},
                   x::CState{X, T},
                  xs::CState{X, T},
                  xp::CState{X, T}) where {X, T}
    # aliases
    tmp = sys.tmp

    # update nonlinear operators
    sys.update!(sys.Gu, x.u, x.p)
    sys.update!(sys.Gp, x.u, x.p)

    # update tangent direction
    sys.xs .= xs

    # compute rhs of Newton system
    b.u  .=  sys.G(x.u, x.p)
    b.u .*= -1.0
    tmp  .=  x.u .- xp.u
    b.p   = -dot(tmp, xs.u) - (x.p - xp.p)*xs.p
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
