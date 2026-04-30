# Find the copied config saved with a run.
function reportConfigPath(runDir::AbstractString)
    tomls = sort(filter(p -> endswith(lowercase(p), ".toml"), readdir(runDir; join = true)))
    isempty(tomls) && error("No TOML config found in run directory: $runDir")
    return first(tomls)
end

# Pull the algorithm label from summary.txt when it is available.
function reportAlgorithm(runDir::AbstractString)
    summaryPath = joinpath(runDir, "summary.txt")
    if isfile(summaryPath)
        for line in eachline(summaryPath)
            startswith(line, "algorithm:") && return strip(split(line, ":", limit = 2)[2])
        end
    end
    isfile(joinpath(runDir, "q_table.bin")) && return "tabular_q_learning"
    isfile(joinpath(runDir, "dqn_agent.bin")) && return "dqn"
    return "unknown"
end

# Last non-NaN value is the latest evaluation checkpoint.
function latestEvalReturn(history::TrainingHistory)
    idx = findlast(!isnan, history.eval_return)
    return isnothing(idx) ? NaN : history.eval_return[idx]
end

# Best non-NaN eval return is the policy-selection metric used in the report.
function bestEvalReturn(history::TrainingHistory)
    vals = filter(!isnan, history.eval_return)
    return isempty(vals) ? NaN : maximum(vals)
end

# Say how the evaluated policy ended, since this is more useful than reward alone.
function endpointStatus(env::AbstractResourceEnv)
    isempty(env.actions_taken) && return "not run"
    lastAction = last(env.actions_taken)
    if lastAction == completeAction(env.cfg)
        return "complete"
    elseif env.state.battery <= 1f-6
        return "battery empty"
    elseif env.t >= env.cfg.env.max_steps
        return "max steps"
    end
    return terminated(env) ? "done" : "not done"
end

# A clean mission means the rover chose complete at the depot with no cargo left.
function cleanEndpoint(env::AbstractResourceEnv)
    isempty(env.actions_taken) && return false
    return last(env.actions_taken) == completeAction(env.cfg) &&
           nearDepot(env.state, env.cfg) &&
           env.state.carried_mass <= 1f-6 &&
           env.state.carried_value <= 1f-6
end

# Evaluate the saved policy if the run contains one.
function evaluateSavedPolicy(runDir::AbstractString, cfg, algorithm::AbstractString)
    if occursin("dqn", lowercase(algorithm)) && isfile(joinpath(runDir, "dqn_agent.bin"))
        env = ContinuousResourceEnv(cfg)
        policy = loadPolicy(joinpath(runDir, "dqn_agent.bin"))
        seed = hasproperty(cfg.training, :eval_seed) ? Int(cfg.training.eval_seed) : Int(cfg.training.seed) + 10_000
        result = evaluateDqn(env, policy; n_episodes = 1, gamma = cfg.training.gamma, seed = seed)
        return result.env
    elseif isfile(joinpath(runDir, "q_table.bin"))
        env = DiscreteResourceEnv(cfg)
        policy = loadPolicy(joinpath(runDir, "q_table.bin"))
        result = evaluateTabular(env, policy; n_episodes = 1, gamma = cfg.training.gamma, seed = Int(cfg.training.seed) + 99)
        return result.env
    end
    return nothing
end

# Build one row for the report summary table.
function reportSummaryRow(runDir::AbstractString)
    cfgPath = reportConfigPath(runDir)
    cfg = loadConfig(cfgPath)
    history = loadHistory(joinpath(runDir, "history.tsv"))
    algorithm = reportAlgorithm(runDir)
    evalEnv = evaluateSavedPolicy(runDir, cfg, algorithm)

    policyReturn = isnothing(evalEnv) ? NaN : sum(Float64.(evalEnv.rewards))
    policyDeposited = isnothing(evalEnv) ? NaN : Float64(evalEnv.total_deposited)
    policyDistance = isnothing(evalEnv) ? NaN : Float64(evalEnv.total_distance)
    policyDrills = isnothing(evalEnv) ? missing : evalEnv.drill_count
    policyDeposits = isnothing(evalEnv) ? missing : evalEnv.deposit_count
    policySteps = isnothing(evalEnv) ? missing : evalEnv.t
    ending = isnothing(evalEnv) ? "not evaluated" : endpointStatus(evalEnv)
    cleanEnd = isnothing(evalEnv) ? false : cleanEndpoint(evalEnv)

    return (
        run = basename(normpath(runDir)),
        algorithm = algorithm,
        episodes = length(history.episodes),
        best_eval_return = bestEvalReturn(history),
        latest_eval_return = latestEvalReturn(history),
        policy_return = policyReturn,
        policy_deposited = policyDeposited,
        policy_distance = policyDistance,
        policy_drills = policyDrills,
        policy_deposits = policyDeposits,
        policy_steps = policySteps,
        ending = ending,
        clean_end = cleanEnd,
        config = basename(cfgPath),
    )
end

defaultReportFigureDir() = joinpath(dirname(@__DIR__), "figures")

# Report tables are easier to read in thousands of dollars.
formatKusd(x) = isnan(x) ? "" : @sprintf("%.1f", x / 1000)
formatFloat(x) = isnan(x) ? "" : @sprintf("%.1f", x)
formatMaybeInt(x) = ismissing(x) ? "" : string(x)

# Markdown version for dropping into the report draft.
function writeReportSummaryMarkdown(path::AbstractString, rows)
    open(path, "w") do io
        println(io, "| Run | Algorithm | Episodes | Best eval (kUSD) | Latest eval (kUSD) | Policy return (kUSD) | Deposited (kUSD) | Drills | Deposits | Distance (m) | Steps | End | Clean? |")
        println(io, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for row in rows
            println(io, "| " * join((
                row.run,
                row.algorithm,
                row.episodes,
                formatKusd(row.best_eval_return),
                formatKusd(row.latest_eval_return),
                formatKusd(row.policy_return),
                formatKusd(row.policy_deposited),
                formatMaybeInt(row.policy_drills),
                formatMaybeInt(row.policy_deposits),
                formatFloat(row.policy_distance),
                formatMaybeInt(row.policy_steps),
                row.ending,
                row.clean_end ? "yes" : "no",
            ), " | ") * " |")
        end
    end
    return path
end

# CSV version for spreadsheets or later plotting.
function writeReportSummaryCsv(path::AbstractString, rows)
    headers = (
        "run", "algorithm", "episodes", "best_eval_return", "latest_eval_return",
        "policy_return", "policy_deposited", "policy_distance", "policy_drills",
        "policy_deposits", "policy_steps", "ending", "clean_end", "config",
    )
    open(path, "w") do io
        println(io, join(headers, ","))
        for row in rows
            println(io, join((
                row.run,
                row.algorithm,
                row.episodes,
                row.best_eval_return,
                row.latest_eval_return,
                row.policy_return,
                row.policy_deposited,
                row.policy_distance,
                formatMaybeInt(row.policy_drills),
                formatMaybeInt(row.policy_deposits),
                formatMaybeInt(row.policy_steps),
                row.ending,
                row.clean_end,
                row.config,
            ), ","))
        end
    end
    return path
end

# Build both table formats from a list of run directories.
function writeReportSummaryTables(runDirs::AbstractVector{<:AbstractString}; outdir::AbstractString = defaultReportFigureDir())
    mkpath(outdir)
    rows = [reportSummaryRow(runDir) for runDir in runDirs]
    mdPath = writeReportSummaryMarkdown(joinpath(outdir, "report_summary_table.md"), rows)
    csvPath = writeReportSummaryCsv(joinpath(outdir, "report_summary_table.csv"), rows)
    return (rows = rows, markdown = mdPath, csv = csvPath)
end
