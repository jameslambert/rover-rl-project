using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using RoverExtraction

if isempty(ARGS)
    error("Usage: julia --project=. scripts/make_report_figures.jl <history1.tsv> [history2.tsv ...]")
end

# Each input is a saved history from a run folder
histories = [loadHistory(path) for path in ARGS]
labels = [splitext(basename(dirname(path)))[1] for path in ARGS]

# Use the copied run config so comparisons keep the right physical units
function configForHistory(path)
    dir = dirname(path)
    tomls = sort(filter(p -> endswith(lowercase(p), ".toml"), readdir(dir; join = true)))
    isempty(tomls) && return nothing
    return loadConfig(first(tomls))
end
cfgs = [configForHistory(path) for path in ARGS]
outdir = joinpath(pwd(), "figures")
mkpath(outdir)

# Standard comparison
plotRunComparison(histories, labels; metric = :eval_return, cfgs = cfgs, savepath = joinpath(outdir, "comparison_eval_return.png"))
plotRunComparison(histories, labels; metric = :raw_return, cfgs = cfgs, savepath = joinpath(outdir, "comparison_raw_return.png"))
plotRunComparison(histories, labels; metric = :deposited_value, cfgs = cfgs, savepath = joinpath(outdir, "comparison_deposited_value.png"))

println("Saved report figures to: $outdir")
