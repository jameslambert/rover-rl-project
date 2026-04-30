# Each training run gets its own timestamped folder
function makeRunDir(label::AbstractString)
    stamp = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
    runDir = joinpath(@__DIR__, "..", "runs", string(label, "_", stamp))
    mkpath(runDir)
    return runDir
end

# Serialize a trained policy or Q table
function savePolicy(path::AbstractString, policy)
    serialize(path, policy)
    return path
end

# Load the saved policy back for evaluation
loadPolicy(path::AbstractString) = deserialize(path)

# Write the short run summary
function writeSummary(path::AbstractString, algorithm::AbstractString, history::TrainingHistory; cfg = nothing)
    lastEval = findlast(!isnan, history.eval_return)
    rewardUnit = isnothing(cfg) || !hasproperty(cfg, :units) || !hasproperty(cfg.units, :reward_unit) ? "" : " " * String(cfg.units.reward_unit)
    valueUnit = isnothing(cfg) || !hasproperty(cfg, :units) || !hasproperty(cfg.units, :carried_value_unit) ? "" : " " * String(cfg.units.carried_value_unit)
    distanceUnit = isnothing(cfg) || !hasproperty(cfg, :units) || !hasproperty(cfg.units, :distance_unit) ? "" : " " * String(cfg.units.distance_unit)
    open(path, "w") do io
        println(io, "algorithm: ", algorithm)
        println(io, "episodes: ", length(history.episodes))
        println(io, @sprintf("final raw return: %.4f%s", history.raw_return[end], rewardUnit))
        println(io, @sprintf("final train return: %.4f%s", history.train_return[end], rewardUnit))
        if !isnothing(lastEval)
            println(io, @sprintf("latest eval return: %.4f%s", history.eval_return[lastEval], rewardUnit))
        end
        println(io, @sprintf("final deposited value: %.4f%s", history.deposited_value[end], valueUnit))
        println(io, @sprintf("final total distance: %.4f%s", history.total_distance[end], distanceUnit))
        println(io, "final drill count: ", history.drill_count[end])
        println(io, "final deposit count: ", history.deposit_count[end])
        println(io, @sprintf("final epsilon: %.4f", history.epsilon[end]))
        println(io, @sprintf("final loss: %.6f", history.loss[end]))
    end
    return path
end
