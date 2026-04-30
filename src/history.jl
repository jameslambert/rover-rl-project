# Moving average for the noisy learning curves
function movingAverage(y::AbstractVector{<:Real}; window::Int = 20)
    n = length(y)
    out = zeros(Float64, n)
    for i in 1:n
        lo = max(1, i - window + 1)
        out[i] = mean(@view y[lo:i])
    end
    return out
end

# Keep every episode metric lined up in one path
function pushHistory!(history::TrainingHistory; episode::Int, steps::Int, raw_return::Real, train_return::Real,
                        eval_return::Real, deposited_value::Real, total_distance::Real, drill_count::Int,
                        deposit_count::Int, epsilon::Real, loss::Real)
    push!(history.episodes, episode)
    push!(history.steps, steps)
    push!(history.raw_return, Float64(raw_return))
    push!(history.train_return, Float64(train_return))
    push!(history.eval_return, Float64(eval_return))
    push!(history.deposited_value, Float64(deposited_value))
    push!(history.total_distance, Float64(total_distance))
    push!(history.drill_count, drill_count)
    push!(history.deposit_count, deposit_count)
    push!(history.epsilon, Float64(epsilon))
    push!(history.loss, Float64(loss))
    return history
end

# Save history as TSV
function saveHistory(path::AbstractString, history::TrainingHistory)
    open(path, "w") do io
        println(io, join((
            "episode", "steps", "raw_return", "train_return", "eval_return", "deposited_value",
            "total_distance", "drill_count", "deposit_count", "epsilon", "loss"
        ), '\t'))
        for i in eachindex(history.episodes)
            println(io, join((
                history.episodes[i],
                history.steps[i],
                history.raw_return[i],
                history.train_return[i],
                history.eval_return[i],
                history.deposited_value[i],
                history.total_distance[i],
                history.drill_count[i],
                history.deposit_count[i],
                history.epsilon[i],
                history.loss[i],
            ), '\t'))
        end
    end
    return path
end

# Load a saved TSV history
function loadHistory(path::AbstractString)
    lines = readlines(path)
    history = TrainingHistory()
    for line in lines[2:end]
        vals = split(line, '\t')
        pushHistory!(history;
            episode = parse(Int, vals[1]),
            steps = parse(Int, vals[2]),
            raw_return = parse(Float64, vals[3]),
            train_return = parse(Float64, vals[4]),
            eval_return = parse(Float64, vals[5]),
            deposited_value = parse(Float64, vals[6]),
            total_distance = parse(Float64, vals[7]),
            drill_count = parse(Int, vals[8]),
            deposit_count = parse(Int, vals[9]),
            epsilon = parse(Float64, vals[10]),
            loss = parse(Float64, vals[11]),
        )
    end
    return history
end
