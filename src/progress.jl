# progress bar created by ChatGPT

mutable struct TrainingProgress
    label::String
    total::Int
    enabled::Bool
    update_every::Int
    start_time::Float64
    last_render::Int
end

# initialize progress reporting state
function TrainingProgress(label::AbstractString, total::Int; enabled::Bool = true, update_every::Int = 1)
    return TrainingProgress(
        String(label),
        max(1, total),
        enabled,
        max(1, update_every),
        time(),
        0,
    )
end

# allow configs to silence progress output
function progressEnabled(cfg)
    if hasproperty(cfg, :training) && hasproperty(cfg.training, :show_progress)
        return Bool(cfg.training.show_progress)
    end
    return true
end

# read progress cadence from config
function progressUpdateEvery(cfg)
    if hasproperty(cfg, :training) && hasproperty(cfg.training, :progress_every_episodes)
        return Int(cfg.training.progress_every_episodes)
    end
    return 1
end

# render progress time compactly
function formatEta(seconds_remaining::Real)
    secs = max(0, round(Int, seconds_remaining))
    hours, rem1 = divrem(secs, 3600)
    minutes, seconds = divrem(rem1, 60)
    if hours > 0
        return @sprintf("%02d:%02d:%02d", hours, minutes, seconds)
    end
    return @sprintf("%02d:%02d", minutes, seconds)
end

# print a stable progress line
function renderProgress(progress::TrainingProgress, current::Int)
    elapsed = max(time() - progress.start_time, 1e-6)
    frac = clamp(current / progress.total, 0.0, 1.0)
    filled = round(Int, 28 * frac)
    bar = repeat("=", filled) * repeat(".", max(0, 28 - filled))
    rate = current / elapsed
    remaining = rate > 1e-9 ? (progress.total - current) / rate : Inf
    eta = isfinite(remaining) ? formatEta(remaining) : "--:--"
    msg = @sprintf(
        "\r%s [%s] %3d%%  %d/%d  elapsed %s  eta %s",
        progress.label,
        bar,
        round(Int, 100 * frac),
        current,
        progress.total,
        formatEta(elapsed),
        eta,
    )
    print(stdout, msg)
    flush(stdout)
    progress.last_render = current
    if current >= progress.total
        print(stdout, '\n')
        flush(stdout)
    end
    return nothing
end

# avoid noisy terminal updates
function maybeRenderProgress!(progress::TrainingProgress, current::Int)
    progress.enabled || return nothing
    if current >= progress.total || current == 1 || current - progress.last_render >= progress.update_every
        renderProgress(progress, current)
    end
    return nothing
end
