<p align="center">
  <img src="assets/logo.svg" alt="Continuation.jl logo" width="640">
</p>

# Continuation.jl

Pseudo-arclength continuation of the solutions of `G(u, p) = 0` in a scalar parameter
`p`. Continuation.jl traces a branch of solutions through a range of the parameter,
including through folds where the branch turns back. It has two interfaces:

- a **generic** interface, for any residual `G`, its Jacobian `Gu` with respect to the
  state and its derivative `Gp` with respect to the parameter;
- a **flow** interface, for **periodic orbits** and **relative periodic orbits** of a
  dynamical system. It builds the multiple-shooting problem of
  [NKSearch.jl](https://github.com/Davide-Lasagna-s-Lab/NKSearch.jl) from time
  integrators written with [Flows.jl](https://github.com/Davide-Lasagna-s-Lab/Flows.jl).

The linear systems are solved with GMRES, without forming any matrix, so the state `u`
can be large, such as a discretised PDE.

## Installation

Continuation.jl and its dependencies are available from the lab registry
[Davide-Lasagna-s-Lab/Registry.jl](https://github.com/Davide-Lasagna-s-Lab/Registry.jl):

```julia
]registry add "git@github.com:Davide-Lasagna-s-Lab/Registry.jl"
]add Continuation
```

The flow interface needs Flows.jl 1.1 or later, for `Flows.set_param!`.

## The method

Each step of the continuation from a point `x = (u, p)` on the branch has two stages.

1. **Prediction.** The tangent `τ` to the branch at `x` is found from the bordered
   system `[Gu Gp] τ = 0`, `⟨τ_prev, τ⟩ = 1`, where `τ_prev` is the tangent at the
   previous point. It stays non-singular at a fold, and it keeps the branch's
   orientation, so the continuation passes folds without special treatment. The
   prediction is `x + ds τ` for the step `ds`.
2. **Correction.** Newton's method, with the Newton–Krylov solver of
   [NKRoots.jl](https://github.com/The-ReSolver/NKRoots.jl), brings the prediction
   back onto the branch, subject to the pseudo-arclength condition that the correction be
   orthogonal to `τ`. The keyword arguments of its `nkroot!`, such as the hookstep that
   restricts the steps to a trust region, are given together as the `NamedTuple`
   `nkroots_opts`.

A point is accepted when the norm of its residual is below `res_tol` and the angle between
the tangent and the secant to the new point is small enough. Otherwise the step is
retried with a smaller `ds`. The starting point is not corrected: `(u, p)` must already
be a solution.

## Generic interface

```julia
continuation!(u, p, (pmin, pmax), G, Gu, Gp, opts=COpts(); direction=Forward())
```

| Argument | Meaning |
|---|---|
| `u` | the starting solution, a vector-like object of type `X`, overwritten with the end of the branch |
| `p` | the parameter of the starting solution |
| `(pmin, pmax)` | the parameter range: a branch ends when it leaves it |
| `G` | the residual: `G(u, p)` returns an `X` |
| `Gu` | the Jacobian of `G` with respect to `u`: `mul!(out, Gu, δu)` |
| `Gp` | the derivative of `G` with respect to `p`, an `X` |

`Gu` and `Gp` are linearised about each new point through
`Continuation.update_linearisation!(Gu, Gp, u, p)`. Its default calls
`Continuation.update!(Gu, u, p)` and then `Continuation.update!(Gp, u, p)`. Extend either
`update!` for your types, or `update_linearisation!` to update both at once.

The state type `X` needs `dot`, `similar`, `zero`, `copy`, `length`, indexing and
broadcasting, as a `Vector` has.

### Example: a fold

`G(u, p) = u² + p` has the two branches `u = ±√(−p)`, which meet at a fold at the origin.
Starting from `(u, p) = (1, −1)`, the continuation goes up to the fold and comes back down
on the other branch:

```julia
using Continuation, LinearAlgebra

G(u, p) = [u[1]^2 + p]

# the Jacobian of G with respect to u, linearised about the current point
struct Jacobian
    u::Vector{Float64}
end
LinearAlgebra.mul!(out::Vector{Float64}, J::Jacobian, δu::Vector{Float64}) =
    (out[1] = 2*J.u[1]*δu[1]; out)

# linearise J about (u, p) and set Gp = ∂G/∂p
function Continuation.update_linearisation!(J::Jacobian, Gp, u, p)
    J.u .= u
    Gp  .= 1
    return nothing
end

u, p = [1.0], -1.0
Gu, Gp = Jacobian(copy(u)), zeros(1)

points = Tuple{Float64, Float64}[]
opts = COpts(ds_init     = 0.05,
             step_method = AdaptiveStepSize(),
             callback    = (u, p) -> (push!(points, (u[1], p)); false))

continuation!(u, p, (-2.0, 1.0), G, Gu, Gp, opts; direction=Forward())
```

`p` rises to just below the fold at `p = 0`, where `u` changes sign. It then falls back
to `p = −2`, and the branch ends on that boundary at `u = −√2`.

## Flow interface: (relative) periodic orbits

```julia
continuation!(z::MVector, p, (pmin, pmax), G, L, F, opts=COpts();
              direction=Forward(), S=nothing, dS=nothing, Lp=nothing,
              δp=1e-6, ϵT=1e-6, fd_order=2, row_order=:ashtari)
```

The orbit is an NKSearch `MVector`, re-exported by Continuation.jl: `N` seeds along the
orbit and its period `T`, or for a relative periodic orbit its period and shift `s`:

```julia
z = MVector((x₁, x₂, x₃), T)        # periodic orbit
z = MVector((x₁, x₂, x₃), T, s)     # relative periodic orbit
```

| Argument | Role | Call |
|---|---|---|
| `G` | nonlinear flow | `G(x, (0, t))` advances `x` in place |
| `L` | linearised flow | `L(couple(x, y), (0, t))` advances `x` and the perturbation `y` |
| `F` | right-hand side, for the phase condition | `F(out, x)` |
| `S` | spatial shift (relative periodic orbits) | `S(x, s)` shifts `x` in place |
| `dS` | its generator | `dS(out, x)` |
| `Lp` | linearised flow forced by `∂f/∂p` (optional) | as `L` |

The parameter of every copy of the flows is set with `Flows.set_param!(term, p)`. Define
it for the types of the terms of your equations. Without `Lp`, the derivative of the
flow with respect to the parameter is a finite difference with step `δp`. The segments of
the orbit are integrated in parallel when Julia has more than one thread.

### Example: the Hopf normal form

For `μ > 0`, `ẋ = μx − y − x r²`, `ẏ = x + μy − y r²` has a periodic orbit on the circle
`r = √μ` with period `2π`:

```julia
using Continuation, Flows

mutable struct Hopf
    μ::Float64
end
function (h::Hopf)(t, x, dxdt)
    r² = x[1]^2 + x[2]^2
    dxdt[1] = h.μ*x[1] - x[2] - x[1]*r²
    dxdt[2] = x[1] + h.μ*x[2] - x[2]*r²
    return dxdt
end

# the linearised equations about x
mutable struct HopfLin
    μ::Float64
end
function (h::HopfLin)(t, x, dxdt, v, dvdt)
    r² = x[1]^2 + x[2]^2
    dvdt[1] = (h.μ - r² - 2x[1]^2)*v[1] + (-1 - 2x[1]*x[2])*v[2]
    dvdt[2] = (1 - 2x[1]*x[2])*v[1] + (h.μ - r² - 2x[2]^2)*v[2]
    return dvdt
end

# how continuation! sets the parameter of each copy of the flows
Flows.set_param!(h::Hopf,    μ) = (h.μ = μ; h)
Flows.set_param!(h::HopfLin, μ) = (h.μ = μ; h)

μ, Δt = 0.5, 1e-3
G = flow(Hopf(μ), RK4(zeros(2)), TimeStepConstant(Δt))
L = flow(couple(Hopf(μ), HopfLin(μ)), RK4(couple(zeros(2), zeros(2))), TimeStepConstant(Δt))
F(out, x) = Hopf(μ)(0, x, out)

# the orbit at μ = 0.5, with two shooting segments
z = MVector(([sqrt(μ), 0.0], [-sqrt(μ), 0.0]), 2π)

opts = COpts(ds_init     = 0.05,
             step_method = AdaptiveStepSize(),
             res_tol     = 1e-9,
             callback    = (z, μ) -> (println("μ = $μ, radius = $(hypot(z[1]...))"); false))
continuation!(z, μ, (0.25, 1.0), G, L, F, opts; direction=Bidirectional())
```

```
μ = 0.5, radius = 0.7071067811865476
μ = 0.5356624339011163, radius = 0.7318896323224637
⋮
μ = 1.0, radius = 0.9999999999999684
μ = 0.46496281037362597, radius = 0.6818818155469641
⋮
μ = 0.25, radius = 0.5000000000000034
```

The radius stays at `√μ` along the branch. The forward branch ends on the boundary
`μ = 1`, and the backward branch, which starts again from `μ = 0.5`, ends on `μ = 0.25`.

For a relative periodic orbit, give the shift `S` and its generator `dS` and start from
`MVector(x, T, s)`.

The residual, Jacobian and parameter derivative that this method builds are also
available on their own, from `Continuation.shooting_operators(z, p, ops)` with
`ops = Continuation.FlowOperators(G, L, F; kwargs...)`. They can be passed to the generic
method.

## Continuation directions

The keyword `direction` sets which way the branch is traced from the starting point.

| Direction | Branch | Returns |
|---|---|---|
| `Forward()` | starts with `p` increasing | `(u, p)` at the end |
| `Backward()` | starts with `p` decreasing | `(u, p)` at the end |
| `Bidirectional()` | `Forward()`, then `Backward()` from the same starting point | `(forward = (u, p), backward = (u, p))` |

The direction only fixes how the branch leaves the starting point. After a fold, a
`Forward()` branch goes on with `p` decreasing.

A branch ends when one of these happens:
- it leaves the parameter range, in which case its last point is corrected onto the
  boundary that it crossed;
- the callback returns `true`;
- it has `max_steps` points.

## Arclength

The inner product of states `x = (u, p)` and `y = (v, q)`, set with `arclength`, defines
the arclength. It fixes the meaning of the step sizes, the normalisation of the tangent
and the turning angle of a step.

| `arclength` | Inner product |
|---|---|
| `UnweightedArclength()` (default) | `⟨u, v⟩ + p q` |
| `WeightedArclength(θ)`, `0 < θ < 1` | `θ/n ⟨u, v⟩ + (1 − θ) p q`, with `n = length(u)` |

With the unweighted inner product, a large state takes most of every step, and the
parameter can move very slowly. `WeightedArclength` divides the state's share by its
dimension. That keeps the steps comparable between problems of different sizes and lets
`θ` set the balance between the state and the parameter.

## Step size

The step along the branch is chosen by `step_method`, between `ds_min` and `ds_max`,
starting from `ds_init`.

- `ConstantStepSize()` (default): every step is `ds_init`. A step whose correction fails
  raises an error.
- `AdaptiveStepSize(; lower_bound=2, upper_bound=4, growth_factor=1.1, shrink_factor=0.5, max_angle=π/12)`
  adapts the step to the number of Newton iterations of each correction. It multiplies the
  step by `growth_factor` after fewer than `lower_bound` iterations, and by
  `shrink_factor` after more than `upper_bound`.
  - **Rejection:** a step is rejected, and retried with `shrink_factor` times the step,
    when its correction does not converge or when the angle between the tangent and the
    secant to the new point exceeds `max_angle`. The angle check keeps the continuation
    from jumping to another branch.
  - **Failure:** a rejection below `ds_min` raises an error.

With a tight `res_tol`, the corrections may never take fewer than `lower_bound`
iterations, and then the step never grows. Set `lower_bound` and `upper_bound` around the
number of iterations a good step takes.

Other rules are subtypes of `Continuation.StepMethod`, which implement
`Continuation.update_step_size(ds, sm, iters)`,
`Continuation.reject_step(ds, sm, reason)` and `Continuation.max_angle(sm)`.

## Options

`COpts` holds every option, set by keyword. See `?COpts` for the full list.

| Group | Options |
|---|---|
| branch | `callback`, `state_func`, `step_method`, `ds_init`, `ds_min`, `ds_max`, `max_steps`, `arclength` |
| prediction | `predict_rtol`, `predict_maxiter` |
| correction | `res_tol`, `correct_maxiter`, `nkroots_opts` (the other keyword arguments of `NKRoots.nkroot!`) |
| output | `verbosity`, `printevery` |

### Callback

`callback(u, p)`, or `callback(u, p, dir)` if it accepts the direction, is called at the
starting point and at every accepted point. Returning `true` ends the branch. `u` is
overwritten by later steps, so copy it to keep it.

### Output

`verbosity` sets what is printed to stdout. Each level adds to the one below.

| Level | Output |
|---|---|
| 0 | nothing |
| 1 | the direction, and a status line for every `printevery`-th step: the parameter, `state_func(u)`, the step, the residual and iteration counts; rejected steps |
| 2 | the status line of every step, the GMRES solve of each prediction, and the table that NKRoots.jl prints for each correction |
| 3 | the GMRES iterations of the prediction |

## License

Continuation.jl is released under the MIT license; see [LICENSE](LICENSE).
