# Code for the interface of the augmented linear system to solve for each
# continuation step.

struct CSystem{X, T, F, O}
     xs::CState{X, T}
      G::F
     Gu::O
     Gp::X
    tmp::X

    function CSystem( x::CState{X, T},
                      G::F,
                     Gu::O,
                     Gp::X) where {X, T, F, O}
        new{X, T, F, O}(similar(x), G, Gu, Gp, similar(x.u))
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
    update!(sys.Gu, x.u, x.p) # TODO: need a external method to update the operator for these combination of arguments
    update!(sys.Gp, x.u, x.p) # TODO: same here

    # update tangent direction
    sys.xs .= xs

    # compute rhs of Newton system
    b.u  .=  sys.G(x.u, x.p) # TODO: need an interface for this operation
    b.u .*= -1.0
    tmp  .=  x.u .- xp.u
    b.p   = -dot(tmp, xs.u) - (x.p - xp.p)*xs.p
end

function mul!(out::CState{X, T},
              sys::CSystem{X, T},
               δx::CState{X, T}) where {X, T}
    # aliases
    xs  = sys.xs
    Gu  = sys.Gu
    Gp  = sys.Gp
    tmp = sys.tmp

    # compute linearised recurrence condition
    mul!(tmps, Gu, δx.u)
    out.u .= tmps
    tmps .= Gp.*δx.p
    out.u .+= tmps

    # compute normality condition
    out.p = dot(xs, δx)

    return out
end
