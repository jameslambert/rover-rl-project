using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using RoverExtraction

if isempty(ARGS)
    error("Usage: julia --project=. scripts/make_report_table.jl <run_dir1> [run_dir2 ...]")
end

# Each argument is a saved run directory that contains history.tsv and a copied config.
runDirs = collect(ARGS)
projectRoot = normpath(joinpath(@__DIR__, ".."))
result = writeReportSummaryTables(runDirs; outdir = joinpath(projectRoot, "figures"))

println("Saved report summary table to:")
println("  ", result.markdown)
println("  ", result.csv)
