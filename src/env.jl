# Action IDs
function actions(env::AbstractResourceEnv)
    return 1:completeAction(env.cfg)
end

# Common done flag for both tabular and continuous worlds
terminated(env::AbstractResourceEnv) = env.done

# Straight-line distance back to the depot, used by rewards and return logic
function distanceToDepot(state::RoverState, cfg)
    return hypot(
        Float32(state.x) - Float32(cfg.env.depot_x),
        Float32(state.y) - Float32(cfg.env.depot_y),
    )
end

# Largest possible depot distance, used to normalize continuous observations
function maxDepotDistance(cfg)
    return hypot(Float32(cfg.env.world_size), Float32(cfg.env.world_size))
end

# Some configs use physical USD costs, older ones use normalized rewards
function hasEconomics(cfg)
    return hasproperty(cfg, :economics)
end

# Pull a physical cost/value when present, otherwise use the older fallback
function economicValue(cfg, name::Symbol, fallback::Real)
    hasEconomics(cfg) || return Float32(fallback)
    return hasproperty(cfg.economics, name) ? Float32(getproperty(cfg.economics, name)) : Float32(fallback)
end

# Every episode starts parked at the depot with an empty hopper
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

# Clear the log while keeping the environment object itself
function emptyLogs!(env::AbstractResourceEnv)
    empty!(env.trajectory)
    empty!(env.rewards)
    empty!(env.actions_taken)
    push!(env.trajectory, copy(env.state))
    return env
end

# Build the discretized MDP version used by tabular Q-learning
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

# Build the continuous-state version used by DQN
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

# Reset the tabular rover without reallocating the whole environment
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

# Reset the continuous rover without reallocating the whole environment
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

# State aggregation - map physical position into a grid bin
function positionBin(x::Real, n::Int, world_size::Real)
    idx = round(Int, 1 + (Float32(x) / Float32(world_size)) * (n - 1))
    return clamp(idx, 1, n)
end

# State aggregation for battery, mass, and carried value
function resourceBin(v::Real, n::Int, maxv::Real)
    frac = Float32(v) / max(Float32(maxv), 1f-6)
    idx = floor(Int, clamp(frac, 0f0, 0.9999f0) * n) + 1
    return clamp(idx, 1, n)
end

# Use the bin center as the rover's physical tabular position
function positionFromIndex(i::Int, n::Int, world_size::Real)
    if n == 1
        return 0f0
    end
    return Float32(world_size) * Float32(i - 1) / Float32(n - 1)
end

# Tabular state - the MDP state is a tuple of bins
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

# DQN state - normalized continuous features plus local purity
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

# Motion reward model - charge distance, load, energy, and wear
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

# Battery draw grows with distance and carried mass
function moveBatteryCost(cfg, distance::Float32, carriedMass::Float32)
    massFrac = carriedMass / Float32(cfg.env.mass_capacity)
    return Float32(cfg.env.move_battery_cost) * distance * (1f0 + Float32(cfg.env.mass_move_coeff) * massFrac)
end

# Depot only actions are allowed inside this radius
nearDepot(s::RoverState, cfg) = distanceToDepot(s, cfg) <= Float32(cfg.env.depot_radius)

# Mission completion threshold is stored as a battery fraction
function completionBatteryThreshold(cfg)
    return hasproperty(cfg.env, :complete_battery_threshold) ? Float32(cfg.env.complete_battery_threshold) : 0.12f0
end

# Completion is only available after returning empty to the depot
function completionAvailable(s::RoverState, cfg)
    return nearDepot(s, cfg) &&
           s.carried_value <= 1f-6 &&
           s.carried_mass <= 1f-6
end

# Clean termination - empty rover, at depot, near reserve battery
function completionAllowed(s::RoverState, cfg)
    batteryFrac = s.battery / max(Float32(cfg.env.battery_capacity), 1f-6)
    return completionAvailable(s, cfg) && batteryFrac <= completionBatteryThreshold(cfg)
end

# Early completion penalty makes "quit while still useful" less attractive
function earlyCompletionPenalty(cfg, s::RoverState)
    threshold = completionBatteryThreshold(cfg)
    batteryFrac = s.battery / max(Float32(cfg.env.battery_capacity), 1f-6)
    surplusFrac = clamp((batteryFrac - threshold) / max(1f0 - threshold, 1f-6), 0f0, 1f0)
    basePenalty = economicValue(cfg, :failed_action_cost, cfg.env.failed_action_penalty)
    extraPenalty = economicValue(
        cfg,
        :completion_early_cost,
        hasproperty(cfg.env, :complete_early_penalty) ? Float32(cfg.env.complete_early_penalty) : basePenalty,
    )
    return basePenalty + extraPenalty * surplusFrac
end

# Some runs forbid drilling at the depot to avoid local farming (in config)
function depotDrillingAllowed(cfg)
    return hasproperty(cfg.env, :allow_depot_drilling) ? Bool(cfg.env.allow_depot_drilling) : true
end

# Continuous rover motion clamped to the square operating area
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

# Tabular rover motion snaps the candidate point back onto the grid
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

# Drill action - convert local purity into mass and carried dollar value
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

# Deposit action - cash out carried value only when the rover is home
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

# Complete action - a clean stop instead of burning down the last battery which causes negative reward
function applyComplete(env::AbstractResourceEnv)
    cfg = env.cfg
    s = env.state
    if !completionAvailable(s, cfg)
        return -economicValue(cfg, :failed_action_cost, cfg.env.failed_action_penalty)
    end

    env.done = true
    if !completionAllowed(s, cfg)
        return -earlyCompletionPenalty(cfg, s)
    end

    return economicValue(cfg, :completion_bonus, hasEconomics(cfg) ? 5000f0 : 0.18f0)
end

# End of step bookkeeping for time cost, terminal checks, and log
function finalizeStep!(env::AbstractResourceEnv, a::Int, reward::Float32)
    env.t += 1
    reward -= economicValue(env.cfg, :time_step_cost, 0f0)
    if !env.done && env.state.battery <= 1f-6
        env.done = true
        reward -= economicValue(env.cfg, :battery_empty_cost, env.cfg.env.battery_empty_penalty)
    elseif !env.done && env.t >= env.cfg.env.max_steps
        env.done = true
    end

    push!(env.actions_taken, a)
    push!(env.rewards, reward)
    push!(env.trajectory, copy(env.state))
    return reward
end

# Tabular MDP transition
function act!(env::DiscreteResourceEnv, a::Int)
    terminated(env) && error("Cannot call act! on a terminated environment. Call reset! first.")
    move_actions = motionActionCount(env.cfg)
    reward = if a <= move_actions
        applyDiscreteMove(env, a)
    elseif a == drillAction(env.cfg)
        applyDrill(env)
    elseif a == depositAction(env.cfg)
        applyDeposit(env)
    elseif a == completeAction(env.cfg)
        applyComplete(env)
    else
        -economicValue(env.cfg, :failed_action_cost, env.cfg.env.failed_action_penalty)
    end
    return finalizeStep!(env, a, reward)
end

# Continuous-state transition
function act!(env::ContinuousResourceEnv, a::Int)
    terminated(env) && error("Cannot call act! on a terminated environment. Call reset! first.")
    move_actions = motionActionCount(env.cfg)
    reward = if a <= move_actions
        applyContinuousMove(env, a)
    elseif a == drillAction(env.cfg)
        applyDrill(env)
    elseif a == depositAction(env.cfg)
        applyDeposit(env)
    elseif a == completeAction(env.cfg)
        applyComplete(env)
    else
        -economicValue(env.cfg, :failed_action_cost, env.cfg.env.failed_action_penalty)
    end
    return finalizeStep!(env, a, reward)
end
