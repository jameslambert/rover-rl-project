using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using RoverExtraction

configPath = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "configs", "minimum.toml")
cfg = loadConfig(configPath)

env = DiscreteResourceEnv(cfg)
algorithm = tabularAlgorithmName(cfg)
result = trainTabular(env, cfg)
runDir = makeRunDir(replace(algorithm, "tabular_" => "minimum_"))

savePolicy(joinpath(runDir, "q_table.bin"), result.Q)
saveHistory(joinpath(runDir, "history.tsv"), result.history)
writeSummary(joinpath(runDir, "summary.txt"), algorithm, result.history; cfg = cfg)
exportStandardFigures(runDir, env, result.history, result.eval_trajectory)
cp(configPath, joinpath(runDir, basename(configPath)); force = true)

println("Saved tabular run to: $runDir")
