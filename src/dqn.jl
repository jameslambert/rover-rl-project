# read dqn layer sizes from config
function hiddenDims(cfg)
    return Int.(collect(cfg.dqn.hidden_dims))
end

# construct the dqn approximator from config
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

# anneal dqn exploration by environment step
function epsilonByStepDqn(cfg, step::Int)
    start = Float32(cfg.dqn.epsilon_start)
    finish = Float32(cfg.dqn.epsilon_end)
    decay = max(1, Int(cfg.dqn.epsilon_decay_steps))
    frac = clamp(Float32(step) / Float32(decay), 0f0, 1f0)
    return start + frac * (finish - start)
end

# keep replay storage bounded
function pushTransition!(buffer::ReplayBuffer, tr::Transition)
    if length(buffer.data) < buffer.capacity
        push!(buffer.data, tr)
    else
        buffer.data[buffer.position] = tr
    end
    buffer.position = (buffer.position % buffer.capacity) + 1
    return buffer
end

# delay updates until replay has enough data
function canSample(buffer::ReplayBuffer, batchSize::Int)
    return length(buffer.data) >= batchSize
end

# draw replay data for dqn updates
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

# fit selected q values to bootstrap targets
function dqnLoss(q, targetQ, batch, gamma::Float32)
    qValues = q(batch.states)
    chosenQ = qValues[CartesianIndex.(batch.actions, 1:length(batch.actions))]
    nextValues = targetQ(batch.next_states)
    maxNext = vec(maximum(nextValues; dims = 1))
    targets = batch.rewards .+ gamma .* (1f0 .- batch.dones) .* maxNext
    td = chosenQ .- targets
    return mean(td .* td)
end

# choose the highest valued neural action
function greedyActionDqn(agent::DQNAgent, obs::AbstractVector{<:Real}; rng = Random.default_rng())
    qValues = vec(agent.q(reshape(Float32.(obs), :, 1)))
    best = maximum(qValues)
    candidates = findall(v -> v == best, qValues)
    return rand(rng, candidates)
end

# initialize online target and replay state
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

# separate learning from episode control
function updateAgent!(agent::DQNAgent, rng)
    if !canSample(agent.buffer, agent.batch_size)
        return NaN
    end

    losses = Float64[]
    # average repeated replay updates for stability
    for _ in 1:agent.gradient_updates
        batch = sampleBatch(agent.buffer, agent.batch_size, rng)
        lossVal, grads = Flux.withgradient(agent.q) do q
            dqnLoss(q, agent.target_q, batch, agent.gamma)
        end
        Flux.update!(agent.opt_state, agent.q, grads[1])
        push!(losses, Float64(lossVal))
    end

    if agent.total_steps % agent.target_sync_every == 0
        agent.target_q = deepcopy(agent.q)
    end

    return mean(losses)
end

# run one greedy dqn episode
function evaluateOneDqn(env::ContinuousResourceEnv, agent::DQNAgent; gamma::Real = 0.99, rng = Random.default_rng())
    rolloutEnv = deepcopy(env)
    reset!(rolloutEnv)
    totalReward = 0f0
    totalDiscounted = 0f0
    gammaF = Float32(gamma)
    step = 0
    while !terminated(rolloutEnv)
        step += 1
        obs = observe(rolloutEnv)
        a = greedyActionDqn(agent, obs; rng = rng)
        r = act!(rolloutEnv, a)
        totalReward += r
        totalDiscounted += gammaF^(step - 1) * r
    end
    return (reward = Float64(totalReward), discounted = Float64(totalDiscounted), env = rolloutEnv)
end

# average greedy dqn rollouts
function evaluateDqn(env::ContinuousResourceEnv, agent::DQNAgent; n_episodes::Int = 10, gamma::Real = 0.99, seed::Int = 0)
    rng = MersenneTwister(seed)
    rewards = Float64[]
    finalEnv = nothing
    for _ in 1:n_episodes
        rollout = evaluateOneDqn(env, agent; gamma = gamma, rng = rng)
        push!(rewards, rollout.reward)
        finalEnv = rollout.env
    end
    return (mean_reward = mean(rewards), trajectory = finalEnv.trajectory, env = finalEnv)
end

# train the dqn agent with replay updates
function trainDqn(env::ContinuousResourceEnv, cfg)
    rng = MersenneTwister(cfg.training.seed)
    obs0 = observe(env)
    agent = initAgent(length(obs0), length(actions(env)), cfg)
    history = TrainingHistory()
    # keep long neural runs observable in the repl
    progress = TrainingProgress(
        "dqn",
        cfg.training.episodes;
        enabled = progressEnabled(cfg),
        update_every = progressUpdateEvery(cfg),
    )

    for episode in 1:cfg.training.episodes
        reset!(env)
        rawReturn = 0f0
        trainReturn = 0f0
        losses = Float64[]

        while !terminated(env)
            # collect experience before replay updates
            agent.total_steps += 1
            epsilon = epsilonByStepDqn(cfg, agent.total_steps)
            obs = observe(env)
            sState = copy(env.state)
            a = rand(rng) < epsilon ? rand(rng, actions(env)) : greedyActionDqn(agent, obs; rng = rng)
            rawR = act!(env, a)
            nextObs = observe(env)
            nextState = copy(env.state)
            trainR = shapedReward(rawR, sState, nextState, terminated(env), agent.gamma, cfg)

            pushTransition!(agent.buffer, Transition(copy(obs), a, trainR, copy(nextObs), terminated(env)))

            # delay optimization until the buffer is warm
            if agent.total_steps >= agent.learning_starts && agent.total_steps % agent.train_every == 0
                lossVal = updateAgent!(agent, rng)
                isnan(lossVal) || push!(losses, lossVal)
            end

            rawReturn += rawR
            trainReturn += trainR
        end

        evalValue = NaN
        # evaluate sparsely to limit training overhead
        if episode % cfg.training.eval_every == 0 || episode == 1 || episode == cfg.training.episodes
            evalValue = evaluateDqn(env, agent; n_episodes = cfg.training.eval_episodes, gamma = agent.gamma, seed = cfg.training.seed + episode).mean_reward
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

    finalEval = evaluateDqn(env, agent; n_episodes = 1, gamma = agent.gamma, seed = cfg.training.seed + 99)
    return (agent = agent, history = history, eval_env = finalEval.env, eval_trajectory = finalEval.trajectory)
end
