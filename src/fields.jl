# Resource field model - smooth ore peaks plus ridges
function resourcePurity(cfg, x::Real, y::Real)
    fieldCfg = cfg.field
    v = Float32(fieldCfg.base_level)

    amps = Float32.(fieldCfg.peak_amplitudes)
    cxs = Float32.(fieldCfg.peak_centers_x)
    cys = Float32.(fieldCfg.peak_centers_y)
    sigmas = Float32.(fieldCfg.peak_sigmas)

    xf = Float32(x)
    yf = Float32(y)

    for i in eachindex(amps)
        dx = xf - cxs[i]
        dy = yf - cys[i]
        v += amps[i] * exp(-(dx * dx + dy * dy) / (2f0 * sigmas[i] * sigmas[i]))
    end

    ridge = Float32(fieldCfg.ridge_amplitude) * (
        0.5f0 + 0.5f0 * sinpi(Float32(fieldCfg.ridge_freq_x) * xf) * cospi(Float32(fieldCfg.ridge_freq_y) * yf)
    )

    maxPurity = hasproperty(fieldCfg, :max_purity) ? Float32(fieldCfg.max_purity) : 1.5f0
    return clamp(v + ridge, 0f0, maxPurity)
end

# Sample the resource field onto a grid for plots and tabular lookup
function fieldGrid(cfg; nx::Int = 100, ny::Int = 100)
    xs = collect(range(0f0, Float32(cfg.env.world_size), length = nx))
    ys = collect(range(0f0, Float32(cfg.env.world_size), length = ny))
    z = [resourcePurity(cfg, x, y) for y in ys, x in xs]
    return (xs = xs, ys = ys, z = Float32.(z))
end
