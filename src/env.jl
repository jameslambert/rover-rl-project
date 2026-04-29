# expose the configured action range
function actions(env::AbstractResourceEnv)
    return 1:depositAction(env.cfg)
end

# share terminal checks across environments
terminated(env::AbstractResourceEnv) = env.done

# measure return distance for rewards and heuristics
function distanceToDepot(state::RoverState, cfg)
    return hypot(
        Float32(state.x) - Float32(cfg.env.depot_x),
        Float32(state.y) - Float32(cfg.env.depot_y),
    )
end

# normalize depot distance features
function maxDepotDistance(cfg)
    return hypot(Float32(cfg.env.world_size), Float32(cfg.env.world_size))
end

# switch between normalized and physical rewards
function hasEconomics(cfg)
    return hasproperty(cfg, :economics)
end

# fall back when economics are absent
function economicValue(cfg, name::Symbol, fallback::Real)
    hasEconomics(cfg) || return Float32(fallback)
    return hasproperty(cfg.economics, name) ? Float32(getproperty(cfg.economics, name)) : Float32(fallback)
end

# start each episode at the depot
function initialState(cfg; snap_to_grid::Bool = false)
    x = Float32(cfg.env.depot_x)
    y = Float32(cfg.env.depot_y)
    if snap_to_grid && hasproperty(cfg, :discretization)
        ix = positionBin(x, cfg.discretization.nx, cfg.env.world_size)
        iy = positionBin(y, cfg.discretization.ny, cfg.env.world_size)
        x = positionFromIndex(ix, cfg.discretization.nx, cfg.env.world_size)
        y = positionFromIndex(iy, cfg.discretization.ny, cfg.env.world_size)
    end
    return RoverState(
        x,
        y,
        Float32(cfg.env.battery_capacity),
        0f0,
        0f0,
    )
end

# preserve the environment while clearing traces
function emptyLogs!(env::AbstractResourceEnv)
    empty!(env.trajectory)
    empty!(env.rewards)
    empty!(env.actions_taken)
    push!(env.trajectory, copy(env.state))
    return env
end

# build the tabular environment
function DiscreteResourceEnv(cfg)
    fg = fieldGrid(cfg; nx = cfg.discretization.nx, ny = cfg.discretization.ny)
    s0 = initialState(cfg; snap_to_grid = true)
    env = DiscreteResourceEnv{Float32}(
        cfg,
        fg.z,
        s0,
        0,
        false,
        0f0,
        0f0,
        0,
        0,
        RoverState{Float32}[],
        Float32[],
        Int[],
    )
    return reset!(env)
end

# build the continuous environment
function ContinuousResourceEnv(cfg; field_resolution::Int = 128)
    fg = fieldGrid(cfg; nx = field_resolution, ny = field_resolution)
    s0 = initialState(cfg; snap_to_grid = false)
    env = ContinuousResourceEnv{Float32}(
        cfg,
        fg.z,
        s0,
        0,
        false,
        0f0,
        0f0,
        0,
        0,
        RoverState{Float32}[],
        Float32[],
        Int[],
    )
    return reset!(env)
end

# reuse allocations between tabular episodes
function reset!(env::DiscreteResourceEnv)
    env.state = initialState(env.cfg; snap_to_grid = true)
    env.t = 0
    env.done = false
    env.total_distance = 0f0
    env.total_deposited = 0f0
    env.deposit_count = 0
    env.drill_count = 0
    return emptyLogs!(env)
end

# reuse allocations between continuous episodes
function reset!(env::ContinuousResourceEnv)
    env.state = initialState(env.cfg; snap_to_grid = false)
    env.t = 0
    env.done = false
    env.total_distance = 0f0
    env.total_deposited = 0f0
    env.deposit_count = 0
    env.drill_count = 0
    return emptyLogs!(env)
end

# map position into a tabular index
function positionBin(x::Real, n::Int, world_size::Real)
    idx = round(Int, 1 + (Float32(x) / Float32(world_size)) * (n - 1))
    return clamp(idx, 1, n)
end

# map resource levels into tabular bins
function resourceBin(v::Real, n::Int, maxv::Real)
    frac = Float32(v) / max(Float32(maxv), 1f-6)
    idx = floor(Int, clamp(frac, 0f0, 0.9999f0) * n) + 1
    return clamp(idx, 1, n)
end

# map a tabular index back to position
function positionFromIndex(i::Int, n::Int, world_size::Real)
    if n == 1
        return 0f0
    end
    return Float32(world_size) * Float32(i - 1) / Float32(n - 1)
end

# encode state for the rover
function observe(env::DiscreteResourceEnv)
    cfg = env.cfg
    s = env.state
    return (
        positionBin(s.x, cfg.discretization.nx, cfg.env.world_size),
        positionBin(s.y, cfg.discretization.ny, cfg.env.world_size),
        resourceBin(s.battery, cfg.discretization.battery_bins, cfg.env.battery_capacity),
        resourceBin(s.carried_mass, cfg.discretization.mass_bins, cfg.env.mass_capacity),
        resourceBin(s.carried_value, cfg.discretization.value_bins, cfg.env.value_capacity),
    )
end

# encode state for the learner
function observe(env::ContinuousResourceEnv)
    cfg = env.cfg
    s = env.state
    return Float32[
        s.x / Float32(cfg.env.world_size),
        s.y / Float32(cfg.env.world_size),
        s.battery / Float32(cfg.env.battery_capacity),
        s.carried_mass / Float32(cfg.env.mass_capacity),
        s.carried_value / Float32(cfg.env.value_capacity),
        distanceToDepot(s, cfg) / maxDepotDistance(cfg),
        resourcePurity(cfg, s.x, s.y),
    ]
end

# price motion in normalized or physical units
function moveCost(cfg, distance::Float32, carriedMass::Float32)
    massFrac = carriedMass / Float32(cfg.env.mass_capacity)
    multiplier = 1f0 + Float32(cfg.env.mass_move_coeff) * massFrac
    if hasEconomics(cfg)
        energyCost = moveBatteryCost(cfg, distance, carriedMass) * economicValue(cfg, :energy_cost_per_kwh, 0f0)
        wearCost = economicValue(cfg, :mobility_wear_cost_per_m, 0f0) * distance * multiplier
        return energyCost + wearCost
    end
    return Float32(cfg.env.move_cost) * distance * multiplier
end

# charge mobility energy by distance and load
function moveBatteryCost(cfg, distance::Float32, carriedMass::Float32)
    massFrac = carriedMass / Float32(cfg.env.mass_capacity)
    return Float32(cfg.env.move_battery_cost) * distance * (1f0 + Float32(cfg.env.mass_move_coeff) * massFrac)
end

# depot only actions by radius
nearDepot(s::RoverState, cfg) = distanceToDepot(s, cfg) <= Float32(cfg.env.depot_radius)

# support configs that disable depot drilling
function depotDrillingAllowed(cfg)
    return hasproperty(cfg.env, :allow_depot_drilling) ? Bool(cfg.env.allow_depot_drilling) : true
end

# keep continuous motion in physical bounds
function applyContinuousMove(env::ContinuousResourceEnv, a::Int)
    cfg = env.cfg
    s = env.state
    dx, dy = motionActionDeltas(cfg)[a]
    step = Float32(cfg.env.move_step)
    xNew = clamp(s.x + step * dx, 0f0, Float32(cfg.env.world_size))
    yNew = clamp(s.y + step * dy, 0f0, Float32(cfg.env.world_size))
    distance = hypot(xNew - s.x, yNew - s.y)
    if distance <= 1f-6
        return -economicValue(cfg, :failed_action_cost, cfg.env.failed_action_penalty)
    end
    battery = max(0f0, s.battery - moveBatteryCost(cfg, distance, s.carried_mass))
    env.state = RoverState(xNew, yNew, battery, s.carried_mass, s.carried_value)
    env.total_distance += distance
    return -moveCost(cfg, distance, s.carried_mass)
end

# snap motion to the tabular grid
function applyDiscreteMove(env::DiscreteResourceEnv, a::Int)
    cfg = env.cfg
    s = env.state
    dx, dy = motionActionDeltas(cfg)[a]
    step = Float32(cfg.env.move_step)
    xCandidate = clamp(s.x + step * dx, 0f0, Float32(cfg.env.world_size))
    yCandidate = clamp(s.y + step * dy, 0f0, Float32(cfg.env.world_size))
    newIx = positionBin(xCandidate, cfg.discretization.nx, cfg.env.world_size)
    newIy = positionBin(yCandidate, cfg.discretization.ny, cfg.env.world_size)
    xNew = positionFromIndex(newIx, cfg.discretization.nx, cfg.env.world_size)
    yNew = positionFromIndex(newIy, cfg.discretization.ny, cfg.env.world_size)
    distance = hypot(xNew - s.x, yNew - s.y)
    if distance <= 1f-6
        return -economicValue(cfg, :failed_action_cost, cfg.env.failed_action_penalty)
    end
    battery = max(0f0, s.battery - moveBatteryCost(cfg, distance, s.carried_mass))
    env.state = RoverState(xNew, yNew, battery, s.carried_mass, s.carried_value)
    env.total_distance += distance
    return -moveCost(cfg, distance, s.carried_mass)
end

# convert local resource quality into carried value
function applyDrill(env::AbstractResourceEnv)
    cfg = env.cfg
    s = env.state
    if !depotDrillingAllowed(cfg) && nearDepot(s, cfg)
        return -economicValue(cfg, :failed_action_cost, cfg.env.failed_action_penalty)
    end
    if s.carried_mass >= Float32(cfg.env.mass_capacity) - 1f-6 || s.battery <= Float32(cfg.env.drill_battery_cost)
        return -economicValue(cfg, :failed_action_cost, cfg.env.failed_action_penalty)
    end

    purity = resourcePurity(cfg, s.x, s.y)
    gainMass = min(Float32(cfg.env.drill_mass), Float32(cfg.env.mass_capacity) - s.carried_mass)
    valuePerKg = economicValue(cfg, :resource_value_per_kg, 1f0)
    gainValue = min(gainMass * purity * valuePerKg, Float32(cfg.env.value_capacity) - s.carried_value)
    newBattery = max(0f0, s.battery - Float32(cfg.env.drill_battery_cost))

    env.state = RoverState(s.x, s.y, newBattery, s.carried_mass + gainMass, s.carried_value + gainValue)
    env.drill_count += 1
    if hasEconomics(cfg)
        energyCost = Float32(cfg.env.drill_battery_cost) * economicValue(cfg, :energy_cost_per_kwh, 0f0)
        wearCost = gainMass * economicValue(cfg, :drill_wear_cost_per_kg, 0f0)
        return -(energyCost + wearCost)
    end
    return -Float32(cfg.env.drill_cost)
end

# pay out cargo only at the depot
function applyDeposit(env::AbstractResourceEnv)
    cfg = env.cfg
    s = env.state
    if !nearDepot(s, cfg) || s.carried_value <= 1f-6
        return -economicValue(cfg, :failed_action_cost, cfg.env.failed_action_penalty)
    end

    reward = if hasEconomics(cfg)
        s.carried_value - economicValue(cfg, :deposit_handling_cost, cfg.env.deposit_cost)
    else
        Float32(cfg.env.deposit_multiplier) * s.carried_value + Float32(cfg.env.deposit_bonus) - Float32(cfg.env.deposit_cost)
    end
    env.total_deposited += s.carried_value
    env.deposit_count += 1
    env.state = RoverState(s.x, s.y, s.battery, 0f0, 0f0)
    return reward
end

# termination and trajectory logging
function finalizeStep!(env::AbstractResourceEnv, a::Int, reward::Float32)
    env.t += 1
    reward -= economicValue(env.cfg, :time_step_cost, 0f0)
    if env.state.battery <= 1f-6
        env.done = true
        reward -= economicValue(env.cfg, :battery_empty_cost, env.cfg.env.battery_empty_penalty)
    elseif env.t >= env.cfg.env.max_steps
        env.done = true
    end

    push!(env.actions_taken, a)
    push!(env.rewards, reward)
    push!(env.trajectory, copy(env.state))
    return reward
end

# tabular actions through one step call
function act!(env::DiscreteResourceEnv, a::Int)
    terminated(env) && error("Cannot call act! on a terminated environment. Call reset! first.")
    move_actions = motionActionCount(env.cfg)
    reward = if a <= move_actions
        applyDiscreteMove(env, a)
    elseif a == drillAction(env.cfg)
        applyDrill(env)
    else
        applyDeposit(env)
    end
    return finalizeStep!(env, a, reward)
end

# continuous actions through one step call
function act!(env::ContinuousResourceEnv, a::Int)
    terminated(env) && error("Cannot call act! on a terminated environment. Call reset! first.")
    move_actions = motionActionCount(env.cfg)
    reward = if a <= move_actions
        applyContinuousMove(env, a)
    elseif a == drillAction(env.cfg)
        applyDrill(env)
    else
        applyDeposit(env)
    end
    return finalizeStep!(env, a, reward)
end
