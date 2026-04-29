using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using RoverExtraction

if isempty(ARGS)
    error("Usage: julia --project=. scripts/make_report_figures.jl <history1.tsv> [history2.tsv ...]")
end

histories = [loadHistory(path) for path in ARGS]
labels = [splitext(basename(dirname(path)))[1] for path in ARGS]
outdir = joinpath(pwd(), "figures")
mkpath(outdir)

plotRunComparison(histories, labels; metric = :eval_return, savepath = joinpath(outdir, "comparison_eval_return.png"))
plotRunComparison(histories, labels; metric = :raw_return, savepath = joinpath(outdir, "comparison_raw_return.png"))
plotRunComparison(histories, labels; metric = :deposited_value, savepath = joinpath(outdir, "comparison_deposited_value.png"))

println("Saved report figures to: $outdir")
