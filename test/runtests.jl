using Test
using RoverExtraction

# Tests created with help of CHATGPT

@testset "Environment smoke tests" begin
    cfgMin = loadConfig(joinpath(@__DIR__, "..", "configs", "minimum.toml"))
    envD = DiscreteResourceEnv(cfgMin)
    @test length(actions(envD)) == cfgMin.env.motion_actions + 3
    @test observe(envD) isa NTuple{5, Int}
    @test !(drillAction(cfgMin) in validActions(envD))
    @test !(depositAction(cfgMin) in validActions(envD))
    @test !(completeAction(cfgMin) in validActions(envD))
    r1 = act!(envD, 1)
    @test r1 <= 0
    reset!(envD)
    @test !terminated(envD)
    rEarlyComplete = act!(envD, completeAction(cfgMin))
    @test rEarlyComplete < 0
    @test terminated(envD)

    cfgBase = loadConfig(joinpath(@__DIR__, "..", "configs", "base.toml"))
    envC = ContinuousResourceEnv(cfgBase)
    @test length(observe(envC)) == 7
    @test drillAction(cfgBase) in validActions(envC)
    @test !(depositAction(cfgBase) in validActions(envC))
    @test !(completeAction(cfgBase) in validActions(envC))
    earlyContinuousReward = act!(envC, completeAction(cfgBase))
    @test earlyContinuousReward < 0
    @test terminated(envC)

    reset!(envC)
    r2 = act!(envC, drillAction(cfgBase))
    @test r2 <= 0

    reset!(envC)
    envC.state = RoverState(Float32(cfgBase.env.depot_x), Float32(cfgBase.env.depot_y), 0.05f0, 0f0, 0f0)
    @test completeAction(cfgBase) in validActions(envC)
    rComplete = act!(envC, completeAction(cfgBase))
    @test rComplete > 0
    @test terminated(envC)

    reset!(envD)
    southD = argmin(last.(motionActionDeltas(cfgMin)))
    for _ in 1:5
        act!(envD, southD)
    end
    blockedDiscreteReward = act!(envD, southD)
    @test blockedDiscreteReward == -Float32(cfgMin.economics.failed_action_cost + cfgMin.economics.time_step_cost)

    reset!(envC)
    southC = argmin(last.(motionActionDeltas(cfgBase)))
    for _ in 1:2
        act!(envC, southC)
    end
    blockedContinuousReward = act!(envC, southC)
    @test blockedContinuousReward == -Float32(cfgBase.env.failed_action_penalty)

end

@testset "Tabular smoke training" begin
    cfg = loadConfig(joinpath(@__DIR__, "..", "configs", "minimum.toml"))
    smokeCfg = patchConfig(cfg, Dict(
        "env" => Dict(
            "motion_actions" => 12,
        ),
        "training" => Dict(
            "episodes" => 8,
            "eval_every" => 4,
            "eval_episodes" => 2,
            "seed" => 3,
        ),
        "tabular" => Dict(
            "method" => "q_learning",
            "alpha_end" => 0.02,
            "alpha_decay_episodes" => 6,
            "epsilon_decay_episodes" => 6,
            "rollout_depth" => 2,
            "rollout_guidance_prob" => 0.0,
        ),
    ))
    env = DiscreteResourceEnv(smokeCfg)
    result = trainTabular(env, smokeCfg)
    @test length(result.history.episodes) == smokeCfg.training.episodes
    @test size(result.Q, 6) == length(actions(env))
    @test length(actions(env)) == smokeCfg.env.motion_actions + 3
end

@testset "DQN smoke training" begin
    cfg = loadConfig(joinpath(@__DIR__, "..", "configs", "base.toml"))
    smokeCfg = patchConfig(cfg, Dict(
        "training" => Dict(
            "episodes" => 6,
            "eval_every" => 3,
            "eval_episodes" => 1,
            "seed" => 5,
        ),
        "dqn" => Dict(
            "buffer_capacity" => 256,
            "batch_size" => 16,
            "learning_starts" => 16,
            "train_every" => 1,
            "gradient_updates" => 1,
            "target_sync_every" => 10,
            "epsilon_decay_steps" => 40,
            "hidden_dims" => [32, 32],
        ),
    ))
    env = ContinuousResourceEnv(smokeCfg)
    result = trainDqn(env, smokeCfg)
    @test length(result.history.episodes) == smokeCfg.training.episodes
    @test result.agent.total_steps > 0
    evalA = evaluateDqn(env, result.agent; n_episodes = 2, gamma = smokeCfg.training.gamma, seed = 1)
    evalB = evaluateDqn(env, result.agent; n_episodes = 2, gamma = smokeCfg.training.gamma, seed = 99)
    @test evalA.mean_reward == evalB.mean_reward
end
