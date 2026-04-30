using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using RoverExtraction

if length(ARGS) < 3
    error("Usage: julia --project=. scripts/evaluate_policy.jl <tabular|dqn> <policy_path> <config_path>")
end

# Evaluation is a greedy rollout using the saved policy and matching config
mode = ARGS[1]
policyPath = ARGS[2]
configPath = ARGS[3]

cfg = loadConfig(configPath)
policy = loadPolicy(policyPath)
outdir = joinpath(dirname(policyPath), string(mode, "_evaluation"))
mkpath(outdir)
rewardUnit = hasproperty(cfg, :units) && hasproperty(cfg.units, :reward_unit) ? " $(cfg.units.reward_unit)" : ""

if mode == "tabular"
    # Tabular policies load as Q tables over the discretized rover state
    env = DiscreteResourceEnv(cfg)
    result = evaluateTabular(env, policy; n_episodes = 1, gamma = cfg.training.gamma, seed = cfg.training.seed + 7)
    plotResourceField(env; savepath = joinpath(outdir, "resource_field.png"))
    plotTrajectory(env, result.trajectory; savepath = joinpath(outdir, "trajectory.png"))
    plotVisitHeatmap(env, result.trajectory; savepath = joinpath(outdir, "visit_heatmap.png"))
    println("Tabular policy mean reward (1 episode): ", result.mean_reward, rewardUnit)
elseif mode == "dqn"
    # DQN policies load as neural Q approximators over continuous features
    env = ContinuousResourceEnv(cfg)
    result = evaluateDqn(env, policy; n_episodes = 1, gamma = cfg.training.gamma, seed = cfg.training.seed + 7)
    plotResourceField(env; savepath = joinpath(outdir, "resource_field.png"))
    plotTrajectory(env, result.trajectory; savepath = joinpath(outdir, "trajectory.png"))
    plotVisitHeatmap(env, result.trajectory; savepath = joinpath(outdir, "visit_heatmap.png"))
    println("DQN policy mean reward (1 episode): ", result.mean_reward, rewardUnit)
else
    error("Unknown mode '$mode'. Use 'tabular' or 'dqn'.")
end

println("Saved evaluation figures to: $outdir")
