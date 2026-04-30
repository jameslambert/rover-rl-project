const DEFAULT_MOTION_ACTIONS = (
    :north,
    :south,
    :east,
    :west,
    :northeast,
    :northwest,
    :southeast,
    :southwest,
)

const ACTIONS = (
    DEFAULT_MOTION_ACTIONS...,
    :drill,
    :deposit,
    :complete,
)

const DRILL_ACTION = length(DEFAULT_MOTION_ACTIONS) + 1
const DEPOSIT_ACTION = length(DEFAULT_MOTION_ACTIONS) + 2
const COMPLETE_ACTION = length(DEFAULT_MOTION_ACTIONS) + 3

# Default motion set
const ACTION_DELTAS = (
    (0.0f0, 1.0f0),
    (0.0f0, -1.0f0),
    (1.0f0, 0.0f0),
    (-1.0f0, 0.0f0),
    (0.70710677f0, 0.70710677f0),
    (-0.70710677f0, 0.70710677f0),
    (0.70710677f0, -0.70710677f0),
    (-0.70710677f0, -0.70710677f0),
    (0.0f0, 0.0f0),
    (0.0f0, 0.0f0),
)

# Configs can ask for more headings without changing the rest of the action list
function motionActionCount(cfg)
    if hasproperty(cfg, :env) && hasproperty(cfg.env, :motion_actions)
        return Int(cfg.env.motion_actions)
    end
    return length(DEFAULT_MOTION_ACTIONS)
end

# Drill always comes right after the motion actions
drillAction(cfg) = motionActionCount(cfg) + 1
# Deposit follows drill
depositAction(cfg) = motionActionCount(cfg) + 2
# Complete is the final non-motion action
completeAction(cfg) = motionActionCount(cfg) + 3

# Make evenly spaced rover headings around the compass
function motionActionDeltas(cfg)
    n = motionActionCount(cfg)
    if n == length(DEFAULT_MOTION_ACTIONS)
        return collect(ACTION_DELTAS[1:n])
    end

    deltas = Vector{Tuple{Float32, Float32}}(undef, n)
    for k in 1:n
        angle = (Float32(pi) / 2f0) - (2f0 * Float32(pi) * Float32(k - 1) / Float32(n))
        dx = Float32(cos(angle))
        dy = Float32(sin(angle))
        deltas[k] = (abs(dx) < 1f-6 ? 0f0 : dx, abs(dy) < 1f-6 ? 0f0 : dy)
    end
    return deltas
end

struct RoverState{T<:Real}
    x::T
    y::T
    battery::T
    carried_mass::T
    carried_value::T
end

# RoverState is tiny, so copying it explicitly is cheap and clear
Base.copy(s::RoverState{T}) where {T} = RoverState{T}(s.x, s.y, s.battery, s.carried_mass, s.carried_value)

abstract type AbstractResourceEnv end

mutable struct DiscreteResourceEnv{T<:Real} <: AbstractResourceEnv
    cfg
    field::Matrix{T}
    state::RoverState{T}
    t::Int
    done::Bool
    total_distance::T
    total_deposited::T
    deposit_count::Int
    drill_count::Int
    trajectory::Vector{RoverState{T}}
    rewards::Vector{T}
    actions_taken::Vector{Int}
end

# Continuous-state environment carries the same mission log as the tabular one
mutable struct ContinuousResourceEnv{T<:Real} <: AbstractResourceEnv
    cfg
    field::Matrix{T}
    state::RoverState{T}
    t::Int
    done::Bool
    total_distance::T
    total_deposited::T
    deposit_count::Int
    drill_count::Int
    trajectory::Vector{RoverState{T}}
    rewards::Vector{T}
    actions_taken::Vector{Int}
end

# One row of training history per episode
Base.@kwdef mutable struct TrainingHistory
    episodes::Vector{Int} = Int[]
    steps::Vector{Int} = Int[]
    raw_return::Vector{Float64} = Float64[]
    train_return::Vector{Float64} = Float64[]
    eval_return::Vector{Float64} = Float64[]
    deposited_value::Vector{Float64} = Float64[]
    total_distance::Vector{Float64} = Float64[]
    drill_count::Vector{Int} = Int[]
    deposit_count::Vector{Int} = Int[]
    epsilon::Vector{Float64} = Float64[]
    loss::Vector{Float64} = Float64[]
end

# One transition sample for experience replay
struct Transition
    state::Vector{Float32}
    action::Int
    reward::Float32
    next_state::Vector{Float32}
    done::Bool
end

# Buffer storage for DQN experience replay
mutable struct ReplayBuffer
    capacity::Int
    data::Vector{Transition}
    position::Int
end

# Start replay storage empty and point at the first write slot
ReplayBuffer(capacity::Int) = ReplayBuffer(capacity, Transition[], 1)

# DQN agent state - online network, target network, replay, and update counters
mutable struct DQNAgent
    q
    target_q
    opt_state
    buffer::ReplayBuffer
    gamma::Float32
    batch_size::Int
    learning_starts::Int
    train_every::Int
    gradient_updates::Int
    target_sync_every::Int
    total_steps::Int
end
