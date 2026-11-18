@testset "Adapative step size       " begin
    # step methods
    constant = ConstantStepSize()
    adaptive = AdaptiveStepSize()

    # updates after an accepted step
    @test Continuation.update_step_size(1.0, constant, rand(1:100)) == 1.0
    @test Continuation.update_step_size(1.0, adaptive, 1)            == 1.1
    @test Continuation.update_step_size(1.0, adaptive, rand(2:4))    == 1.0
    @test Continuation.update_step_size(1.0, adaptive, rand(5:100))  == 0.5

    # rejected steps
    @test Continuation.reject_step(1.0, adaptive, "reason") == 0.5
    @test_throws "constant step size ds = 1.0: some reason" Continuation.reject_step(1.0, constant, "some reason")
    @test Continuation.max_angle(constant) == float(π)
    @test Continuation.max_angle(adaptive) == π/12

    # arguments
    @test_throws "must not exceed upper_bound" AdaptiveStepSize(lower_bound=5, upper_bound=4)
    @test_throws "growth_factor must be greater than 1" AdaptiveStepSize(growth_factor=1)
    @test_throws "shrink_factor must lie in (0, 1)" AdaptiveStepSize(shrink_factor=1)
    @test_throws "max_angle must lie in (0, π]" AdaptiveStepSize(max_angle=0)
end
