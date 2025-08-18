@testset "Adapative step size       " begin
    # step methods
    constant = ConstantStepSize()
    adaptive = AdaptiveStepSize()

    # tests
    @test FlowContinuation.update_step_size(1.0, constant, rand(1:100)) == 1.0
    @test FlowContinuation.update_step_size(1.0, adaptive, rand(1:2))   == 1.1
    @test FlowContinuation.update_step_size(1.0, adaptive, rand(3:8))   == 1.0
    @test FlowContinuation.update_step_size(1.0, adaptive, rand(9:100)) == 0.5
end
