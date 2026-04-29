# accept either an environment or raw config
function cfgFromEnvOrCfg(env_or_cfg)
    return hasproperty(env_or_cfg, :cfg) ? env_or_cfg.cfg : env_or_cfg
end

# read optional plot unit labels
function unitLabel(cfg, section::Symbol, name::Symbol, fallback::AbstractString)
    isnothing(cfg) && return fallback
    hasproperty(cfg, section) || return fallback
    sectionCfg = getproperty(cfg, section)
    return hasproperty(sectionCfg, name) ? String(getproperty(sectionCfg, name)) : fallback
end

# attach reward units when available
function rewardLabel(cfg)
    unit = unitLabel(cfg, :units, :reward_unit, "")
    return isempty(unit) ? "return" : "return ($unit)"
end

# attach distance units when available
function distanceLabel(cfg, axis::AbstractString)
    unit = unitLabel(cfg, :units, :distance_unit, "")
    return isempty(unit) ? axis : "$axis ($unit)"
end

# plot raw and evaluated return
function plotLearningCurves(history::TrainingHistory; window::Int = 20, cfg = nothing, savepath::Union{Nothing, AbstractString} = nothing)
    p = plot(
        history.episodes,
        history.raw_return;
        label = "raw return",
        xlabel = "episode",
        ylabel = rewardLabel(cfg),
        title = "Learning curve",
        lw = 2,
    )
    plot!(p, history.episodes, movingAverage(history.raw_return; window = window); label = "raw moving avg", lw = 3)

    good = .!isnan.(history.eval_return)
    if any(good)
        scatter!(p, history.episodes[good], history.eval_return[good]; label = "eval return", ms = 3)
    end

    isnothing(savepath) || savefig(p, savepath)
    return p
end

# compare raw and shaped rewards
function plotRewardBreakdown(history::TrainingHistory; window::Int = 20, cfg = nothing, savepath::Union{Nothing, AbstractString} = nothing)
    p = plot(
        history.episodes,
        movingAverage(history.raw_return; window = window);
        label = "raw reward",
        xlabel = "episode",
        ylabel = "moving average " * rewardLabel(cfg),
        title = "Reward curves",
        lw = 3,
    )
    plot!(p, history.episodes, movingAverage(history.train_return; window = window); label = "training reward", lw = 3, linestyle = :dash)
    isnothing(savepath) || savefig(p, savepath)
    return p
end

# visualize where value can be collected
function plotResourceField(env_or_cfg; grid_n::Int = 100, savepath::Union{Nothing, AbstractString} = nothing)
    cfg = cfgFromEnvOrCfg(env_or_cfg)
    fg = fieldGrid(cfg; nx = grid_n, ny = grid_n)
    resourceLabel = unitLabel(cfg, :units, :resource_field_label, "purity")
    p = heatmap(
        fg.xs,
        fg.ys,
        fg.z;
        xlabel = distanceLabel(cfg, "x"),
        ylabel = distanceLabel(cfg, "y"),
        title = "Resource field",
        aspect_ratio = :equal,
        colorbar_title = resourceLabel,
    )
    scatter!(p, [cfg.env.depot_x], [cfg.env.depot_y]; label = "depot", markershape = :star5, markersize = 8)
    isnothing(savepath) || savefig(p, savepath)
    return p
end

# overlay a policy path on the field
function plotTrajectory(env_or_cfg, trajectory::AbstractVector{<:RoverState}; savepath::Union{Nothing, AbstractString} = nothing)
    cfg = cfgFromEnvOrCfg(env_or_cfg)
    p = plotResourceField(cfg)
    xs = [s.x for s in trajectory]
    ys = [s.y for s in trajectory]
    plot!(p, xs, ys; label = "trajectory", lw = 2)
    scatter!(p, [first(xs)], [first(ys)]; label = "start", markersize = 5)
    scatter!(p, [last(xs)], [last(ys)]; label = "end", markersize = 5)
    isnothing(savepath) || savefig(p, savepath)
    return p
end

# show where the rover spends time
function plotVisitHeatmap(env_or_cfg, trajectory::AbstractVector{<:RoverState}; nbins::Int = 25, savepath::Union{Nothing, AbstractString} = nothing)
    cfg = cfgFromEnvOrCfg(env_or_cfg)
    h = zeros(Float64, nbins, nbins)
    world = Float32(cfg.env.world_size)
    for s in trajectory
        ix = clamp(floor(Int, (s.x / world) * nbins) + 1, 1, nbins)
        iy = clamp(floor(Int, (s.y / world) * nbins) + 1, 1, nbins)
        h[iy, ix] += 1
    end
    xs = range(0, cfg.env.world_size, length = nbins)
    ys = range(0, cfg.env.world_size, length = nbins)
    p = heatmap(xs, ys, h; xlabel = distanceLabel(cfg, "x"), ylabel = distanceLabel(cfg, "y"), title = "Visited-state heatmap", aspect_ratio = :equal, colorbar_title = "visits")
    scatter!(p, [cfg.env.depot_x], [cfg.env.depot_y]; label = "depot", markershape = :star5, markersize = 7)
    isnothing(savepath) || savefig(p, savepath)
    return p
end

# show extraction and return behavior
function plotDepotSummary(history::TrainingHistory; window::Int = 20, cfg = nothing, savepath::Union{Nothing, AbstractString} = nothing)
    valueUnit = unitLabel(cfg, :units, :carried_value_unit, "value")
    p = plot(
        history.episodes,
        movingAverage(history.deposited_value; window = window) ./ 1000;
        label = "deposited value",
        xlabel = "episode",
        ylabel = "moving average (thousands $valueUnit)",
        title = "Depot and extraction summary",
        lw = 3,
        yaxis = :left,
    )
    p2 = twinx(p)
    plot!(p2, history.episodes, movingAverage(Float64.(history.drill_count); window = window); label = "drill count", lw = 2, linestyle = :dash, yaxis = :right)
    plot!(p2, history.episodes, movingAverage(Float64.(history.deposit_count); window = window); label = "deposit count", lw = 2, linestyle = :dot, yaxis = :right)
    yaxis!(p2, "moving average (count)")
    isnothing(savepath) || savefig(p, savepath)
    return p
end

# compare saved training histories
function plotRunComparison(histories::AbstractVector{TrainingHistory}, labels::AbstractVector{<:AbstractString}; metric::Symbol = :eval_return,
                             window::Int = 20, savepath::Union{Nothing, AbstractString} = nothing)
    p = plot(xlabel = "episode", ylabel = String(metric), title = "Run comparison")
    for (history, label) in zip(histories, labels)
        y = getproperty(history, metric)
        yPlot = metric in (:raw_return, :train_return, :deposited_value) ? movingAverage(y; window = window) : y
        plot!(p, history.episodes, yPlot; label = label, lw = 3)
    end
    isnothing(savepath) || savefig(p, savepath)
    return p
end

# write the common report figures
function exportStandardFigures(outdir::AbstractString, env_or_cfg, history::TrainingHistory, trajectory::AbstractVector{<:RoverState})
    mkpath(outdir)
    cfg = cfgFromEnvOrCfg(env_or_cfg)
    plotLearningCurves(history; cfg = cfg, savepath = joinpath(outdir, "learning_curve.png"))
    plotRewardBreakdown(history; cfg = cfg, savepath = joinpath(outdir, "reward_curve.png"))
    plotResourceField(env_or_cfg; savepath = joinpath(outdir, "resource_field.png"))
    plotTrajectory(env_or_cfg, trajectory; savepath = joinpath(outdir, "trajectory.png"))
    plotVisitHeatmap(env_or_cfg, trajectory; savepath = joinpath(outdir, "visit_heatmap.png"))
    plotDepotSummary(history; cfg = cfg, savepath = joinpath(outdir, "depot_summary.png"))
    return outdir
end
