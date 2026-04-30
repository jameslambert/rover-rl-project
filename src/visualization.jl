# Plotting code assisted by CHATGPT

function cfgFromEnvOrCfg(env_or_cfg)
    return hasproperty(env_or_cfg, :cfg) ? env_or_cfg.cfg : env_or_cfg
end

function unitLabel(cfg, section::Symbol, name::Symbol, fallback::AbstractString)
    isnothing(cfg) && return fallback
    hasproperty(cfg, section) || return fallback
    sectionCfg = getproperty(cfg, section)
    return hasproperty(sectionCfg, name) ? String(getproperty(sectionCfg, name)) : fallback
end

function isDollarUnit(unit::AbstractString)
    normalized = replace(lowercase(strip(unit)), "\$" => "usd")
    return normalized in ("usd", "us dollars", "dollars")
end

function normalizedRewardConfig(cfg)
    return !isnothing(cfg) && !hasproperty(cfg, :economics)
end

function rewardPlotScale(cfg)
    unit = unitLabel(cfg, :units, :reward_unit, "")
    isDollarUnit(unit) && return 1000.0
    return 1.0
end

function rewardLabel(cfg)
    unit = unitLabel(cfg, :units, :reward_unit, "")
    if isDollarUnit(unit) || normalizedRewardConfig(cfg)
        return "return (thousands USD)"
    end
    return isempty(unit) ? "return" : "return ($unit)"
end

function valuePlotScale(cfg)
    unit = unitLabel(cfg, :units, :carried_value_unit, "")
    isDollarUnit(unit) && return 1000.0
    return 1.0
end

function valueLabel(cfg)
    unit = unitLabel(cfg, :units, :carried_value_unit, "")
    if isDollarUnit(unit) || normalizedRewardConfig(cfg)
        return "thousands USD"
    end
    return isempty(unit) ? "value" : unit
end

function distanceLabel(cfg, axis::AbstractString)
    unit = unitLabel(cfg, :units, :distance_unit, "")
    return isempty(unit) ? axis : "$axis ($unit)"
end

function plotLearningCurves(history::TrainingHistory; window::Int = 20, cfg = nothing, savepath::Union{Nothing, AbstractString} = nothing)
    rewardScale = rewardPlotScale(cfg)
    rawReturn = history.raw_return ./ rewardScale
    evalReturn = history.eval_return ./ rewardScale
    p = plot(
        history.episodes,
        rawReturn;
        label = "raw return",
        xlabel = "episode",
        ylabel = rewardLabel(cfg),
        title = "Learning curve",
        lw = 2,
    )
    plot!(p, history.episodes, movingAverage(rawReturn; window = window); label = "raw moving avg", lw = 3)

    good = .!isnan.(history.eval_return)
    if any(good)
        scatter!(p, history.episodes[good], evalReturn[good]; label = "eval return", ms = 3)
    end

    isnothing(savepath) || savefig(p, savepath)
    return p
end

function plotRewardBreakdown(history::TrainingHistory; window::Int = 20, cfg = nothing, savepath::Union{Nothing, AbstractString} = nothing)
    rewardScale = rewardPlotScale(cfg)
    rawReturn = history.raw_return ./ rewardScale
    trainReturn = history.train_return ./ rewardScale
    p = plot(
        history.episodes,
        movingAverage(rawReturn; window = window);
        label = "raw reward",
        xlabel = "episode",
        ylabel = "moving average " * rewardLabel(cfg),
        title = "Reward curves",
        lw = 3,
    )
    plot!(p, history.episodes, movingAverage(trainReturn; window = window); label = "training reward", lw = 3, linestyle = :dash)
    isnothing(savepath) || savefig(p, savepath)
    return p
end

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

function plotDepotSummary(history::TrainingHistory; window::Int = 20, cfg = nothing, savepath::Union{Nothing, AbstractString} = nothing)
    valueScale = valuePlotScale(cfg)
    p = plot(
        history.episodes,
        movingAverage(history.deposited_value ./ valueScale; window = window);
        label = "deposited value",
        xlabel = "episode",
        ylabel = "moving average ($(valueLabel(cfg)))",
        title = "Depot and extraction summary",
        lw = 3,
        color = :blue,
        legend = :topleft,
    )
    p2 = twinx(p)
    plot!(
        p2,
        history.episodes,
        movingAverage(Float64.(history.drill_count); window = window);
        label = "drill count",
        lw = 2,
        linestyle = :dash,
        color = :orange,
        legend = :topright,
    )
    plot!(
        p2,
        history.episodes,
        movingAverage(Float64.(history.deposit_count); window = window);
        label = "deposit count",
        lw = 2,
        linestyle = :dot,
        color = :green,
        legend = :topright,
    )
    yaxis!(p2, "moving average (count)")
    isnothing(savepath) || savefig(p, savepath)
    return p
end

function plotRunComparison(histories::AbstractVector{TrainingHistory}, labels::AbstractVector{<:AbstractString}; metric::Symbol = :eval_return,
                             window::Int = 20, cfgs = nothing, savepath::Union{Nothing, AbstractString} = nothing)
    cfgForLabel = isnothing(cfgs) || isempty(cfgs) ? nothing : first(cfgs)
    ylabel = metric in (:raw_return, :train_return, :eval_return) ? rewardLabel(cfgForLabel) :
             metric == :deposited_value ? valueLabel(cfgForLabel) :
             String(metric)
    p = plot(xlabel = "episode", ylabel = ylabel, title = "Run comparison")
    for (i, (history, label)) in enumerate(zip(histories, labels))
        cfg = isnothing(cfgs) ? nothing : cfgs[i]
        y = getproperty(history, metric)
        scale = metric in (:raw_return, :train_return, :eval_return) ? rewardPlotScale(cfg) :
                metric == :deposited_value ? valuePlotScale(cfg) :
                1.0
        yScaled = y ./ scale
        yPlot = metric in (:raw_return, :train_return, :deposited_value) ? movingAverage(yScaled; window = window) : yScaled
        plot!(p, history.episodes, yPlot; label = label, lw = 3)
    end
    isnothing(savepath) || savefig(p, savepath)
    return p
end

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
