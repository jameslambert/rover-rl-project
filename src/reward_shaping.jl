# Potential function for reward shaping encourages states that look mission-useful
function shapingPotential(state::RoverState, cfg)
    shaping = cfg.shaping
    purityTerm = Float32(shaping.purity_weight) * resourcePurity(cfg, state.x, state.y)
    cargoFrac = state.carried_value / Float32(cfg.env.value_capacity)
    cargoTerm = Float32(shaping.cargo_weight) * cargoFrac
    distanceFrac = distanceToDepot(state, cfg) / maxDepotDistance(cfg)
    returnTerm = -Float32(shaping.depot_weight) * cargoFrac * distanceFrac

    batteryWeight = hasproperty(shaping, :battery_weight) ? Float32(shaping.battery_weight) : 0f0
    reserveWeight = hasproperty(shaping, :reserve_weight) ? Float32(shaping.reserve_weight) : 0f0
    batteryFrac = state.battery / Float32(cfg.env.battery_capacity)
    returnBattery = moveBatteryCost(cfg, distanceToDepot(state, cfg), state.carried_mass) / Float32(cfg.env.battery_capacity)
    reserveMargin = clamp(batteryFrac - returnBattery, -1f0, 1f0)

    batteryTerm = batteryWeight * batteryFrac
    reserveTerm = reserveWeight * cargoFrac * reserveMargin
    return purityTerm + cargoTerm + returnTerm + batteryTerm + reserveTerm
end

# Potential-based shaping - add progress hints without changing the final task or optimal policy. Used the potential function from class
function shapedReward(raw_reward::Real, state::RoverState, nextState::RoverState, done::Bool, gamma::Real, cfg)
    cfg.shaping.enabled || return Float32(raw_reward)
    betaS = shapingPotential(state, cfg)
    betaSp = done ? 0f0 : shapingPotential(nextState, cfg)
    return Float32(raw_reward) + Float32(gamma) * betaSp - betaS
end
