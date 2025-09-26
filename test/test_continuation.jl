@testset "Saddle node continuation  " begin
    for use_hookstep in [false, true], use_nkroots in [true, false]
        # construct problem
        x0 = sqrt.([5.0])
        p0 = -5.0
        xs = Float64[]
        ps = Float64[]

        # keep track of continuation state using callback
        function mycallback(x, p)
            push!(xs, x[1])
            push!(ps, p)
            return false
        end

        # continuation options
        opts = COpts(ds_init     = 0.1,
                    res_tol      = 1e-12,
                    maxiter      = 10,
                    callback     = mycallback,
                    state_func   = u->u[1],
                    step_method  = AdaptiveStepSize(),
                    verbose      = false,
                    use_hookstep = use_hookstep,
                    use_nkroots  = use_nkroots
                    )

        # perform continuation
        continuation!(x0, p0, (-5, 1), G, Gx([1.0]), [1.0], update!, opts, direction=:forward)

        # check continuation curve
        @test norm(xs[1:argmax(ps)-1]   - sqrt.(.-ps[1:argmax(ps)-1]), Inf)   < 1e-12
        @test norm(xs[argmax(ps)+1:end] + sqrt.(.-ps[argmax(ps)+1:end]), Inf) < 1e-12
    end
end
