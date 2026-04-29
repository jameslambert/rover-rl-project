using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using RoverExtraction

configPath = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "configs", "base.toml")
cfg = loadConfig(configPath)

env = ContinuousResourceEnv(cfg)
result = trainDqn(env, cfg)
runDir = makeRunDir("base_dqn")

savePolicy(joinpath(runDir, "dqn_agent.bin"), result.agent)
saveHistory(joinpath(runDir, "history.tsv"), result.history)
writeSummary(joinpath(runDir, "summary.txt"), "dqn", result.history; cfg = cfg)
exportStandardFigures(runDir, env, result.history, result.eval_trajectory)
cp(configPath, joinpath(runDir, basename(configPath)); force = true)

println("Saved DQN run to: $runDir")
