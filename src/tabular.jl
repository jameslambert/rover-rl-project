# Epsilon-greedy exploration
function epsilonByEpisode(cfg, episode::Int)
    start = Float32(cfg.tabular.epsilon_start)
    finish = Float32(cfg.tabular.epsilon_end)
    decay = max(1, Int(cfg.tabular.epsilon_decay_episodes))
    frac = clamp(Float32(episode - 1) / Float32(decay), 0f0, 1f0)
    return start + frac * (finish - start)
end

# Pick which tabular update rule this run is using
function tabularMethod(cfg)
    if hasproperty(cfg.tabular, :method)
        return Symbol(lowercase(String(cfg.tabular.method)))
    end
    return :q_learning
end

# Old functions for SARSA, tried using this to see how it compared to tabular q-learning

# Eligibility traces use lambda to decide how far back credit should reach
traceLambda(cfg) = hasproperty(cfg.tabular, :lambda) ? Float32(cfg.tabular.lambda) : 0f0
# Rollout depth is the short lookahead horizon for the trial policy
rolloutDepth(cfg) = hasproperty(cfg.tabular, :rollout_depth) ? Int(cfg.tabular.rollout_depth) : 0
# More rollout samples means more averaging before choosing an action
rolloutSamples(cfg) = hasproperty(cfg.tabular, :rollout_samples) ? Int(cfg.tabular.rollout_samples) : 1
# This is the small chance that exploration uses guided rollout instead of random motion
rolloutGuidanceProb(cfg) = hasproperty(cfg.tabular, :rollout_guidance_prob) ? Float32(cfg.tabular.rollout_guidance_prob) : 0f0

# Keep run folder names tied to the tabular method we actually used
function tabularAlgorithmName(cfg)
    method = tabularMethod(cfg)
    if method == :sarsa_lambda
        return "tabular_sarsa_lambda"
    elseif method == :sarsa
        return "tabular_sarsa"
    end
    return "tabular_q_learning"
end

# The Q table is the discretized state space plus actions
function stateShape(env::DiscreteResourceEnv)
    cfg = env.cfg
    return (
        cfg.discretization.nx,
        cfg.discretization.ny,
        cfg.discretization.battery_bins,
        cfg.discretization.mass_bins,
        cfg.discretization.value_bins,
        length(actions(env)),
    )
end

# Create empty Q table
function initQTable(env::DiscreteResourceEnv)
    return zeros(Float32, stateShape(env)...)
end

# Greedy policy with random tie-breaking from class
function greedyAction(Q::Array{Float32, 6}, stateIdx::NTuple{5, Int}; rng = Random.default_rng())
    values = collect(@view Q[stateIdx..., :])
    best = maximum(values)
    candidates = findall(v -> v == best, values)
    return rand(rng, candidates)
end

# Screen out motion actions that would just push into the world boundary
function validMotionActions(env::AbstractResourceEnv)
    cfg = env.cfg
    s = env.state
    valid = Int[]
    for a in 1:motionActionCount(cfg)
        xNew, yNew = nextMotionState(env, a)
        if hypot(xNew - s.x, yNew - s.y) > 1f-6
            push!(valid, a)
        end
    end
    return valid
end

# Allowed-action filtering keeps the policy from learning on impossible choices
function validActions(env::AbstractResourceEnv)
    cfg = env.cfg
    s = env.state
    valid = validMotionActions(env)

    can_drill_here = !hasproperty(cfg.env, :allow_depot_drilling) || Bool(cfg.env.allow_depot_drilling) || !nearDepot(s, cfg)
    if can_drill_here &&
       s.carried_mass < Float32(cfg.env.mass_capacity) - 1f-6 &&
       s.battery > Float32(cfg.env.drill_battery_cost)
        push!(valid, drillAction(cfg))
    end

    if nearDepot(s, cfg) && s.carried_value > 1f-6
        push!(valid, depositAction(cfg))
    end

    if completionAllowed(s, cfg)
        push!(valid, completeAction(cfg))
    end

    return isempty(valid) ? collect(actions(env)) : valid
end

# Greedy action selection, but only over actions the rover can really take
function greedyValidAction(env::DiscreteResourceEnv, Q::Array{Float32, 6}; rng = Random.default_rng())
    stateIdx = observe(env)
    candidates = validActions(env)
    best = maximum(a -> Q[stateIdx..., a], candidates)
    bestActions = filter(a -> Q[stateIdx..., a] == best, candidates)
    return rand(rng, bestActions)
end

# Bellman backup helper
function maxValidQ(env::DiscreteResourceEnv, Q::Array{Float32, 6})
    stateIdx = observe(env)
    return maximum(a -> Q[stateIdx..., a], validActions(env))
end

# Quick reserve check: how much battery would be left after going to depot
function returnBatteryMargin(state::RoverState, cfg)
    required = moveBatteryCost(cfg, distanceToDepot(state, cfg), state.carried_mass)
    return state.battery - required
end

# Lightweight target selection for rollout guidance toward a useful ore patch. Like a heuristic policy to help the agent learn
function targetResourcePeak(env::AbstractResourceEnv)
    cfg = env.cfg
    s = env.state
    xPeaks = Float32.(cfg.field.peak_centers_x)
    yPeaks = Float32.(cfg.field.peak_centers_y)
    amps = Float32.(cfg.field.peak_amplitudes)

    bestIdx = 1
    bestScore = -Inf32
    for i in eachindex(amps)
        dist = hypot(xPeaks[i] - s.x, yPeaks[i] - s.y)
        batteryCost = moveBatteryCost(cfg, dist, s.carried_mass)
        score = amps[i] - 0.45f0 * dist - 0.75f0 * batteryCost
        if score > bestScore
            bestScore = score
            bestIdx = i
        end
    end
    return (xPeaks[bestIdx], yPeaks[bestIdx])
end

# Motion model preview for lookahead - this does not move the real rover
function nextMotionState(env::ContinuousResourceEnv, a::Int)
    cfg = env.cfg
    s = env.state
    dx, dy = motionActionDeltas(cfg)[a]
    step = Float32(cfg.env.move_step)
    xNew = clamp(s.x + step * dx, 0f0, Float32(cfg.env.world_size))
    yNew = clamp(s.y + step * dy, 0f0, Float32(cfg.env.world_size))
    return (xNew, yNew)
end

# Snapped back to the tabular grid
function nextMotionState(env::DiscreteResourceEnv, a::Int)
    cfg = env.cfg
    s = env.state
    dx, dy = motionActionDeltas(cfg)[a]
    step = Float32(cfg.env.move_step)
    xCandidate = clamp(s.x + step * dx, 0f0, Float32(cfg.env.world_size))
    yCandidate = clamp(s.y + step * dy, 0f0, Float32(cfg.env.world_size))
    ix = positionBin(xCandidate, cfg.discretization.nx, cfg.env.world_size)
    iy = positionBin(yCandidate, cfg.discretization.ny, cfg.env.world_size)
    return (
        positionFromIndex(ix, cfg.discretization.nx, cfg.env.world_size),
        positionFromIndex(iy, cfg.discretization.ny, cfg.env.world_size),
    )
end

# Greedy one-step steering toward a target point, used in hueristics
function bestMotionActionToward(env::AbstractResourceEnv, targetX::Real, targetY::Real; rng = Random.default_rng())
    cfg = env.cfg
    s = env.state
    bestAction = 1
    bestScore = -Inf32
    for a in 1:motionActionCount(cfg)
        xNew, yNew = nextMotionState(env, a)
        distance = hypot(xNew - s.x, yNew - s.y)
        distance <= 1f-6 && continue
        targetDistance = hypot(Float32(targetX) - xNew, Float32(targetY) - yNew)
        score = -targetDistance - 0.1f0 * distance
        if score > bestScore
            bestScore = score
            bestAction = a
        end
    end
    return bestAction
end

# Rollout policy - a simple mission heuristic used during lookahead
function heuristicRolloutAction(env::AbstractResourceEnv; rng = Random.default_rng())
    cfg = env.cfg
    s = env.state
    carriedValue = s.carried_value
    carriedMass = s.carried_mass
    purity = resourcePurity(cfg, s.x, s.y)
    drillIdx = drillAction(cfg)
    depositIdx = depositAction(cfg)
    completeIdx = completeAction(cfg)

    if completionAllowed(s, cfg)
        # If the mission is done the rollout should stop there
        return completeIdx
    end

    if nearDepot(s, cfg) && carriedValue > 1f-4
        # Depositing cargo beats wandering around with money in the rover
        return depositIdx
    end

    reserveMargin = returnBatteryMargin(s, cfg)
    reserveFrac = reserveMargin / max(Float32(cfg.env.battery_capacity), 1f-6)
    if carriedValue > 1f-4 && reserveFrac < 0.12f0
        # Low reserve with cargo means head home first
        return bestMotionActionToward(env, cfg.env.depot_x, cfg.env.depot_y; rng = rng)
    end

    if carriedMass >= 0.75f0 * Float32(cfg.env.mass_capacity) || carriedValue >= 0.55f0 * Float32(cfg.env.value_capacity)
        return bestMotionActionToward(env, cfg.env.depot_x, cfg.env.depot_y; rng = rng)
    end

    enoughBatteryForDrill = s.battery > Float32(cfg.env.drill_battery_cost) + moveBatteryCost(cfg, distanceToDepot(s, cfg), carriedMass)
    hasCapacity = carriedMass <= Float32(cfg.env.mass_capacity) - Float32(cfg.env.drill_mass) / 2f0
    depotDrillOk = !hasproperty(cfg.env, :allow_depot_drilling) || Bool(cfg.env.allow_depot_drilling) || !nearDepot(s, cfg)
    if depotDrillOk && purity >= 0.45f0 && enoughBatteryForDrill && hasCapacity
        # Drill when the local field is worth it and we still have a way back
        return drillIdx
    end

    if reserveFrac < 0.25f0
        # Do not wait until the battery situation is desperate before returning
        return bestMotionActionToward(env, cfg.env.depot_x, cfg.env.depot_y; rng = rng)
    end

    # Otherwise point the rover at the best-looking reachable peak
    targetX, targetY = targetResourcePeak(env)
    return bestMotionActionToward(env, targetX, targetY; rng = rng)
end

# Rollout evaluation - simulate a few steps, then go to Q table
function rolloutReturn(env::DiscreteResourceEnv, Q, depth::Int, gamma::Float32, cfg; rng = Random.default_rng())
    total = 0f0
    discount = 1f0
    remaining = depth
    while remaining > 0 && !terminated(env)
        sState = copy(env.state)
        a = heuristicRolloutAction(env; rng = rng)
        rawR = act!(env, a)
        spState = copy(env.state)
        trainR = shapedReward(rawR, sState, spState, terminated(env), gamma, cfg)
        total += discount * trainR
        discount *= gamma
        remaining -= 1
    end

    if remaining == 0 && !terminated(env) && !isnothing(Q)
        total += discount * maxValidQ(env, Q)
    end
    return total
end

# Rollout lookahead from class - try each feasible action in a copied environment
function rolloutLookaheadAction(env::DiscreteResourceEnv, Q; gamma::Real = 0.99, depth::Int = 4, n_rollouts::Int = 1, rng = Random.default_rng())
    cfg = env.cfg
    gammaF = Float32(gamma)
    bestAction = 1
    bestValue = -Inf32

    for a in validActions(env)
        value = 0f0
        for _ in 1:max(1, n_rollouts)
            trialEnv = deepcopy(env)
            sState = copy(trialEnv.state)
            rawR = act!(trialEnv, a)
            spState = copy(trialEnv.state)
            trainR = shapedReward(rawR, sState, spState, terminated(trialEnv), gammaF, cfg)
            rolloutValue = if terminated(trialEnv)
                0f0
            else
                gammaF * rolloutReturn(trialEnv, Q, max(0, depth - 1), gammaF, cfg; rng = rng)
            end
            value += trainR + rolloutValue
        end
        value /= max(1, n_rollouts)
        if value > bestValue
            bestValue = value
            bestAction = a
        end
    end
    return bestAction
end

# Behavior policy - mix greedy action based on Q table, random exploration, and occasional hueristic rollout guidance
function behaviorAction(env::DiscreteResourceEnv, Q, cfg, episode::Int; rng = Random.default_rng())
    epsilon = epsilonByEpisode(cfg, episode)
    if rand(rng) >= epsilon
        return greedyValidAction(env, Q; rng = rng)
    end

    rolloutProb = rolloutGuidanceProb(cfg)
    if rolloutProb > 0f0 && rand(rng) < rolloutProb
        return rolloutLookaheadAction(
            env,
            Q;
            gamma = cfg.training.gamma,
            depth = rolloutDepth(cfg),
            n_rollouts = rolloutSamples(cfg),
            rng = rng,
        )
    end
    return rand(rng, validActions(env))
end

# Evaluation rollout with exploration turned off
function evaluateOneTabular(env::DiscreteResourceEnv, Q; gamma::Real = 0.99, rng = Random.default_rng())
    rolloutEnv = deepcopy(env)
    reset!(rolloutEnv)
    totalReward = 0f0
    totalDiscounted = 0f0
    gammaF = Float32(gamma)
    step = 0
    while !terminated(rolloutEnv)
        step += 1
        a = greedyValidAction(rolloutEnv, Q; rng = rng)
        r = act!(rolloutEnv, a)
        totalReward += r
        totalDiscounted += gammaF^(step - 1) * r
    end
    return (reward = Float64(totalReward), discounted = Float64(totalDiscounted), env = rolloutEnv)
end

# Average several evaluation rollouts so one tiebreak does not dominate the score
function evaluateTabular(env::DiscreteResourceEnv, Q; n_episodes::Int = 10, gamma::Real = 0.99, seed::Int = 0)
    rng = MersenneTwister(seed)
    rewards = Float64[]
    finalEnv = nothing
    for _ in 1:n_episodes
        rollout = evaluateOneTabular(env, Q; gamma = gamma, rng = rng)
        push!(rewards, rollout.reward)
        finalEnv = rollout.env
    end
    return (mean_reward = mean(rewards), trajectory = finalEnv.trajectory, env = finalEnv)
end

# Learning-rate schedule
function alphaByEpisode(cfg, episode::Int)
    start = Float32(cfg.tabular.alpha)
    hasproperty(cfg.tabular, :alpha_end) || return start
    finish = Float32(cfg.tabular.alpha_end)
    decay = hasproperty(cfg.tabular, :alpha_decay_episodes) ?
        max(1, Int(cfg.tabular.alpha_decay_episodes)) :
        max(1, Int(cfg.training.episodes))
    frac = clamp(Float32(episode - 1) / Float32(decay), 0f0, 1f0)
    return start + frac * (finish - start)
end

# Q-learning update: off-policy temporal-difference backup.
function qLearningEpisode!(env::DiscreteResourceEnv, Q, cfg, gamma::Float32, episode::Int, rng)
    rawReturn = 0f0
    trainReturn = 0f0
    alpha = alphaByEpisode(cfg, episode)
    while !terminated(env)
        # Current grid cell is the state used for this TD update.
        stateIdx = observe(env)
        sState = copy(env.state)
        a = behaviorAction(env, Q, cfg, episode; rng = rng)
        rawR = act!(env, a)
        spState = copy(env.state)
        trainR = shapedReward(rawR, sState, spState, terminated(env), gamma, cfg)

        # Bellman backup: reward now plus the best reachable future value.
        target = if terminated(env)
            trainR
        else
            trainR + gamma * maxValidQ(env, Q)
        end

        Q[stateIdx..., a] += alpha * (target - Q[stateIdx..., a])
        rawReturn += rawR
        trainReturn += trainR
    end
    return (raw_return = rawReturn, train_return = trainReturn)
end

# This is also from the old SARSA experiments

# SARSA on-policy TD updates, with lambda traces
function sarsaEpisode!(env::DiscreteResourceEnv, Q, cfg, gamma::Float32, episode::Int, rng; use_traces::Bool = false)
    rawReturn = 0f0
    trainReturn = 0f0
    alpha = Float32(cfg.tabular.alpha)
    traceLambdaValue = traceLambda(cfg)
    traces = Dict{NTuple{6, Int}, Float32}()

    stateIdx = observe(env)
    a = behaviorAction(env, Q, cfg, episode; rng = rng)

    while !terminated(env)
        sState = copy(env.state)
        rawR = act!(env, a)
        spIdx = observe(env)
        spState = copy(env.state)
        trainR = shapedReward(rawR, sState, spState, terminated(env), gamma, cfg)

        nextAction = terminated(env) ? 0 : behaviorAction(env, Q, cfg, episode; rng = rng)
        bootstrap = terminated(env) ? 0f0 : gamma * Q[spIdx..., nextAction]
        delta = trainR + bootstrap - Q[stateIdx..., a]

        if use_traces
            decayTraces!(traces, gamma * traceLambdaValue)
            key = (stateIdx..., a)
            traces[key] = get(traces, key, 0f0) + 1f0
            for (traceKey, traceValue) in traces
                Q[traceKey...] += alpha * delta * traceValue
            end
        else
            Q[stateIdx..., a] += alpha * delta
        end

        rawReturn += rawR
        trainReturn += trainR
        stateIdx = spIdx
        a = nextAction
    end
    return (raw_return = rawReturn, train_return = trainReturn)
end

function decayTraces!(traces::Dict{NTuple{6, Int}, Float32}, factor::Float32)
    expired = NTuple{6, Int}[]
    for (key, value) in traces
        newValue = value * factor
        if newValue <= 1f-5
            push!(expired, key)
        else
            traces[key] = newValue
        end
    end
    for key in expired
        delete!(traces, key)
    end
    return traces
end

# Training driver for tabular method
function trainTabular(env::DiscreteResourceEnv, cfg)
    rng = MersenneTwister(cfg.training.seed)
    Q = initQTable(env)
    history = TrainingHistory()
    gamma = Float32(cfg.training.gamma)
    method = tabularMethod(cfg)
    # Long tabular runs need a simple cockpit-style progress readout.
    progress = TrainingProgress(
        tabularAlgorithmName(cfg),
        cfg.training.episodes;
        enabled = progressEnabled(cfg),
        update_every = progressUpdateEvery(cfg),
    )

    for episode in 1:cfg.training.episodes
        reset!(env)
        # Dispatch to Q-learning, SARSA, or SARSA(lambda). SARSA is for experimentation
        rollout = if method == :sarsa
            sarsaEpisode!(env, Q, cfg, gamma, episode, rng; use_traces = false)
        elseif method == :sarsa_lambda
            sarsaEpisode!(env, Q, cfg, gamma, episode, rng; use_traces = true)
        else
            qLearningEpisode!(env, Q, cfg, gamma, episode, rng)
        end

        evalValue = NaN
        # Check policy quality every so often without slowing every episode
        if episode % cfg.training.eval_every == 0 || episode == 1 || episode == cfg.training.episodes
            evalValue = evaluateTabular(
                env,
                Q;
                n_episodes = cfg.training.eval_episodes,
                gamma = gamma,
                seed = cfg.training.seed + episode,
            ).mean_reward
        end

        pushHistory!(history;
            episode = episode,
            steps = env.t,
            raw_return = rollout.raw_return,
            train_return = rollout.train_return,
            eval_return = evalValue,
            deposited_value = env.total_deposited,
            total_distance = env.total_distance,
            drill_count = env.drill_count,
            deposit_count = env.deposit_count,
            epsilon = epsilonByEpisode(cfg, episode),
            loss = NaN,
        )
        maybeRenderProgress!(progress, episode)
    end

    finalEval = evaluateTabular(env, Q; n_episodes = 1, gamma = gamma, seed = cfg.training.seed + 99)
    return (Q = Q, history = history, eval_env = finalEval.env, eval_trajectory = finalEval.trajectory)
end

trainQLearning(env::DiscreteResourceEnv, cfg) = trainTabular(env, cfg)
