using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf
using RoverExtraction

# Default to the baseline config, but let the command line pick the final one
configPath = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "configs", "base.toml")
cfg = loadConfig(configPath)

# DQN uses the continuous rover state and a neural Q approximation
env = ContinuousResourceEnv(cfg)
result = trainDqn(env, cfg)
runDir = makeRunDir("base_dqn")

# Save the selected policy, best if configured that way
savePolicy(joinpath(runDir, "dqn_agent.bin"), result.agent)
if result.used_best_eval_policy
    # Keep the final network too
    savePolicy(joinpath(runDir, "dqn_agent_final.bin"), result.final_agent)
end
saveHistory(joinpath(runDir, "history.tsv"), result.history)
writeSummary(joinpath(runDir, "summary.txt"), "dqn", result.history; cfg = cfg)
if result.used_best_eval_policy
    # Put the checkpoint choice in the summary
    open(joinpath(runDir, "summary.txt"), "a") do io
        println(io, "saved policy selection: best eval checkpoint")
        println(io, "saved policy episode: ", result.selected_episode)
        println(io, @sprintf("saved policy eval return: %.4f", result.selected_eval_return))
        println(io, "final episode policy also saved: dqn_agent_final.bin")
    end
end
# Standard plots use the same unit basis as tabular runs
exportStandardFigures(runDir, env, result.history, result.eval_trajectory)
cp(configPath, joinpath(runDir, basename(configPath)); force = true)

println("Saved DQN run to: $runDir")
