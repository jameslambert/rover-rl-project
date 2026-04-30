# Hidden layers come straight from the DQN config
function hiddenDims(cfg)
    return Int.(collect(cfg.dqn.hidden_dims))
end

# Reward scaling keeps the fitted Q targets from being giant dollar numbers
function dqnRewardScale(cfg)
    return hasproperty(cfg.dqn, :reward_scale) ? Float32(cfg.dqn.reward_scale) : 1f0
end

# Best checkpoint selection helps when the final network drifts late in training
function useBestEvalPolicy(cfg)
    return hasproperty(cfg.training, :use_best_eval_policy) && Bool(cfg.training.use_best_eval_policy)
end

# Fixed eval seeds eliminate noise
function dqnEvalSeed(cfg)
    return hasproperty(cfg.training, :eval_seed) ? Int(cfg.training.eval_seed) : Int(cfg.training.seed) + 10_000
end

# Build the Q approximaton network used by fitted Q iteration
function buildQNetwork(inputDim::Int, outputDim::Int, hiddenDims::AbstractVector{<:Integer})
    layers = Any[]
    inDim = inputDim
    for h in hiddenDims
        push!(layers, Dense(inDim => h, relu))
        inDim = h
    end
    push!(layers, Dense(inDim => outputDim))
    return Chain(layers...)
end

# Epsilon-greedy exploration scheduled by rover steps
function epsilonByStepDqn(cfg, step::Int)
    start = Float32(cfg.dqn.epsilon_start)
    finish = Float32(cfg.dqn.epsilon_end)
    decay = max(1, Int(cfg.dqn.epsilon_decay_steps))
    frac = clamp(Float32(step) / Float32(decay), 0f0, 1f0)
    return start + frac * (finish - start)
end

# Experience replay buffer - keep the newest samples in a queue
function pushTransition!(buffer::ReplayBuffer, tr::Transition)
    if length(buffer.data) < buffer.capacity
        push!(buffer.data, tr)
    else
        buffer.data[buffer.position] = tr
    end
    buffer.position = (buffer.position % buffer.capacity) + 1
    return buffer
end

# Wait until replay has enough samples to make a minibatch
function canSample(buffer::ReplayBuffer, batchSize::Int)
    return length(buffer.data) >= batchSize
end

# Sample a minibatch from experience replay for the DQN update
function sampleBatch(buffer::ReplayBuffer, batchSize::Int, rng)
    idxs = rand(rng, 1:length(buffer.data), batchSize)
    stateDim = length(buffer.data[1].state)
    states = Array{Float32}(undef, stateDim, batchSize)
    nextStates = Array{Float32}(undef, stateDim, batchSize)
    actions = Vector{Int}(undef, batchSize)
    rewards = Vector{Float32}(undef, batchSize)
    dones = Vector{Float32}(undef, batchSize)

    for (j, idx) in enumerate(idxs)
        tr = buffer.data[idx]
        states[:, j] = tr.state
        nextStates[:, j] = tr.next_state
        actions[j] = tr.action
        rewards[j] = tr.reward
        dones[j] = tr.done ? 1f0 : 0f0
    end

    return (states = states, actions = actions, rewards = rewards, next_states = nextStates, dones = dones)
end

# Update feasible actions from state so the Bellman target stays reasonable
function validActionsFromObservation(cfg, obs::AbstractVector{<:Real})
    x = Float32(obs[1]) * Float32(cfg.env.world_size)
    y = Float32(obs[2]) * Float32(cfg.env.world_size)
    battery = Float32(obs[3]) * Float32(cfg.env.battery_capacity)
    carriedMass = Float32(obs[4]) * Float32(cfg.env.mass_capacity)
    carriedValue = Float32(obs[5]) * Float32(cfg.env.value_capacity)

    valid = Int[]
    for a in 1:motionActionCount(cfg)
        dx, dy = motionActionDeltas(cfg)[a]
        step = Float32(cfg.env.move_step)
        xNew = clamp(x + step * dx, 0f0, Float32(cfg.env.world_size))
        yNew = clamp(y + step * dy, 0f0, Float32(cfg.env.world_size))
        if hypot(xNew - x, yNew - y) > 1f-6
            push!(valid, a)
        end
    end

    s = RoverState(x, y, battery, carriedMass, carriedValue)
    can_drill_here = depotDrillingAllowed(cfg) || !nearDepot(s, cfg)
    if can_drill_here &&
       carriedMass < Float32(cfg.env.mass_capacity) - 1f-6 &&
       battery > Float32(cfg.env.drill_battery_cost)
        push!(valid, drillAction(cfg))
    end

    if nearDepot(s, cfg) && carriedValue > 1f-6
        push!(valid, depositAction(cfg))
    end

    if completionAllowed(s, cfg)
        push!(valid, completeAction(cfg))
    end

    return isempty(valid) ? collect(1:completeAction(cfg)) : valid
end

# Max over actions the rover could actually take.
function maxValidNextQ(nextValues, nextStates, cfg)
    out = Vector{Float32}(undef, size(nextValues, 2))
    for j in axes(nextValues, 2)
        valid = validActionsFromObservation(cfg, @view nextStates[:, j])
        best = -Inf32
        for a in valid
            best = max(best, Float32(nextValues[a, j]))
        end
        out[j] = best
    end
    return out
end

# Fixed target network backup with invalid actions eliminated
function dqnTargets(targetQ, batch, gamma::Float32, cfg)
    nextValues = targetQ(batch.next_states)
    maxNext = maxValidNextQ(nextValues, batch.next_states, cfg)
    return batch.rewards .+ gamma .* (1f0 .- batch.dones) .* maxNext
end

# Fitted Q update - match chosen Q values to the TD targets
function dqnLoss(q, batch, targets)
    qValues = q(batch.states)
    chosenQ = qValues[CartesianIndex.(batch.actions, 1:length(batch.actions))]
    td = chosenQ .- targets
    return mean(td .* td)
end

# Greedy neural policy
function greedyActionDqn(agent::DQNAgent, obs::AbstractVector{<:Real}; rng = Random.default_rng(), random_ties::Bool = true)
    qValues = vec(agent.q(reshape(Float32.(obs), :, 1)))
    best = maximum(qValues)
    candidates = findall(v -> v == best, qValues)
    return random_ties ? rand(rng, candidates) : first(candidates)
end

# Greedy DQN action over actions the rover could actually take from state
function greedyValidActionDqn(env::ContinuousResourceEnv, agent::DQNAgent, obs::AbstractVector{<:Real}; rng = Random.default_rng(), random_ties::Bool = true)
    qValues = vec(agent.q(reshape(Float32.(obs), :, 1)))
    candidates = validActions(env)
    best = maximum(a -> qValues[a], candidates)
    bestActions = filter(a -> qValues[a] == best, candidates)
    return random_ties ? rand(rng, bestActions) : first(bestActions)
end

# Initialize online Q, target Q, optimizer state, and replay memory
function initAgent(inputDim::Int, outputDim::Int, cfg)
    q = buildQNetwork(inputDim, outputDim, hiddenDims(cfg))
    targetQ = deepcopy(q)
    opt_state = Flux.setup(Adam(Float32(cfg.dqn.learning_rate)), q)
    return DQNAgent(
        q,
        targetQ,
        opt_state,
        ReplayBuffer(Int(cfg.dqn.buffer_capacity)),
        Float32(cfg.training.gamma),
        Int(cfg.dqn.batch_size),
        Int(cfg.dqn.learning_starts),
        Int(cfg.dqn.train_every),
        Int(cfg.dqn.gradient_updates),
        Int(cfg.dqn.target_sync_every),
        0,
    )
end

# Best checkpoint snapshot
function snapshotDqnAgent(agent::DQNAgent)
    return DQNAgent(
        deepcopy(agent.q),
        deepcopy(agent.target_q),
        nothing,
        ReplayBuffer(0),
        agent.gamma,
        agent.batch_size,
        agent.learning_starts,
        agent.train_every,
        agent.gradient_updates,
        agent.target_sync_every,
        agent.total_steps,
    )
end

# One DQN learning pass over replay, separate from the episode loop
function updateAgent!(agent::DQNAgent, rng, cfg)
    if !canSample(agent.buffer, agent.batch_size)
        return NaN
    end

    losses = Float64[]
    # Multiple gradient updates are just repeated fitted Q backups on replay
    for _ in 1:agent.gradient_updates
        batch = sampleBatch(agent.buffer, agent.batch_size, rng)
        targets = dqnTargets(agent.target_q, batch, agent.gamma, cfg)
        lossVal, grads = Flux.withgradient(agent.q) do q
            dqnLoss(q, batch, targets)
        end
        Flux.update!(agent.opt_state, agent.q, grads[1])
        push!(losses, Float64(lossVal))
    end

    if agent.total_steps % agent.target_sync_every == 0
        # Fixed Q-target trick, refresh the target network only occasionally
        agent.target_q = deepcopy(agent.q)
    end

    return mean(losses)
end

# Evaluation rollout with the DQN policy and no exploration
function evaluateOneDqn(env::ContinuousResourceEnv, agent::DQNAgent; gamma::Real = 0.99, rng = Random.default_rng(), random_ties::Bool = false)
    rolloutEnv = deepcopy(env)
    reset!(rolloutEnv)
    totalReward = 0f0
    totalDiscounted = 0f0
    gammaF = Float32(gamma)
    step = 0
    while !terminated(rolloutEnv)
        step += 1
        obs = observe(rolloutEnv)
        a = greedyValidActionDqn(rolloutEnv, agent, obs; rng = rng, random_ties = random_ties)
        r = act!(rolloutEnv, a)
        totalReward += r
        totalDiscounted += gammaF^(step - 1) * r
    end
    return (reward = Float64(totalReward), discounted = Float64(totalDiscounted), env = rolloutEnv)
end

# Average DQN evaluation rollouts on a fixed, deterministic greedy policy
function evaluateDqn(env::ContinuousResourceEnv, agent::DQNAgent; n_episodes::Int = 10, gamma::Real = 0.99, seed::Int = 0, random_ties::Bool = false)
    rng = MersenneTwister(seed)
    rewards = Float64[]
    finalEnv = nothing
    for _ in 1:n_episodes
        rollout = evaluateOneDqn(env, agent; gamma = gamma, rng = rng, random_ties = random_ties)
        push!(rewards, rollout.reward)
        finalEnv = rollout.env
    end
    return (mean_reward = mean(rewards), trajectory = finalEnv.trajectory, env = finalEnv)
end

# DQN training loop - collect experience, replay it, and check policy
function trainDqn(env::ContinuousResourceEnv, cfg)
    rng = MersenneTwister(cfg.training.seed)
    obs0 = observe(env)
    agent = initAgent(length(obs0), length(actions(env)), cfg)
    history = TrainingHistory()
    rewardScale = dqnRewardScale(cfg)
    # Progress readout.
    progress = TrainingProgress(
        "dqn",
        cfg.training.episodes;
        enabled = progressEnabled(cfg),
        update_every = progressUpdateEvery(cfg),
    )
    chooseBestEval = useBestEvalPolicy(cfg)
    evalSeed = dqnEvalSeed(cfg)
    bestEvalValue = -Inf
    bestEvalEpisode = 0
    bestAgent = nothing

    for episode in 1:cfg.training.episodes
        reset!(env)
        rawReturn = 0f0
        trainReturn = 0f0
        losses = Float64[]

        while !terminated(env)
            agent.total_steps += 1
            epsilon = epsilonByStepDqn(cfg, agent.total_steps)
            obs = observe(env)
            sState = copy(env.state)
            a = rand(rng) < epsilon ? rand(rng, validActions(env)) : greedyValidActionDqn(env, agent, obs; rng = rng)
            rawR = act!(env, a)
            nextObs = observe(env)
            nextState = copy(env.state)
            trainR = shapedReward(rawR, sState, nextState, terminated(env), agent.gamma, cfg)

            pushTransition!(agent.buffer, Transition(copy(obs), a, trainR / rewardScale, copy(nextObs), terminated(env)))

            # Do not train until the replay buffer has enough varied experience
            if agent.total_steps >= agent.learning_starts && agent.total_steps % agent.train_every == 0
                lossVal = updateAgent!(agent, rng, cfg)
                isnan(lossVal) || push!(losses, lossVal)
            end

            rawReturn += rawR
            trainReturn += trainR
        end

        evalValue = NaN
        # Sparse evaluation
        if episode % cfg.training.eval_every == 0 || episode == 1 || episode == cfg.training.episodes
            evalValue = evaluateDqn(env, agent; n_episodes = cfg.training.eval_episodes, gamma = agent.gamma, seed = evalSeed).mean_reward
            if chooseBestEval && evalValue > bestEvalValue
                bestEvalValue = evalValue
                bestEvalEpisode = episode
                bestAgent = snapshotDqnAgent(agent)
            end
        end

        pushHistory!(history;
            episode = episode,
            steps = env.t,
            raw_return = rawReturn,
            train_return = trainReturn,
            eval_return = evalValue,
            deposited_value = env.total_deposited,
            total_distance = env.total_distance,
            drill_count = env.drill_count,
            deposit_count = env.deposit_count,
            epsilon = epsilonByStepDqn(cfg, agent.total_steps),
            loss = isempty(losses) ? NaN : mean(losses),
        )
        maybeRenderProgress!(progress, episode)
    end

    selectedAgent = chooseBestEval && !isnothing(bestAgent) ? bestAgent : agent
    selectedEpisode = chooseBestEval && !isnothing(bestAgent) ? bestEvalEpisode : cfg.training.episodes
    selectedEval = chooseBestEval && !isnothing(bestAgent) ? bestEvalValue : history.eval_return[findlast(!isnan, history.eval_return)]
    finalEval = evaluateDqn(env, selectedAgent; n_episodes = 1, gamma = selectedAgent.gamma, seed = evalSeed)
    return (
        agent = selectedAgent,
        final_agent = agent,
        history = history,
        eval_env = finalEval.env,
        eval_trajectory = finalEval.trajectory,
        used_best_eval_policy = chooseBestEval,
        selected_episode = selectedEpisode,
        selected_eval_return = selectedEval,
        best_eval_episode = bestEvalEpisode,
        best_eval_return = bestEvalValue,
    )
end
