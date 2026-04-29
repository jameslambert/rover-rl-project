module RoverExtraction

using Dates
using DelimitedFiles
using Flux
using Plots
using Printf
using ProgressLogging
using Random
using Serialization
using Statistics
using TOML

include("types.jl")
include("config.jl")
include("fields.jl")
include("env.jl")
include("reward_shaping.jl")
include("history.jl")
include("progress.jl")
include("tabular.jl")
include("dqn.jl")
include("visualization.jl")
include("io.jl")

export ACTIONS,
       DRILL_ACTION,
       DEPOSIT_ACTION,
       drillAction,
       depositAction,
       motionActionCount,
       motionActionDeltas,
       RoverState,
       DiscreteResourceEnv,
       ContinuousResourceEnv,
       TrainingHistory,
       ReplayBuffer,
       DQNAgent,
       loadConfig,
       patchConfig,
       actions,
       observe,
       validActions,
       reset!,
       terminated,
       act!,
       resourcePurity,
       fieldGrid,
       distanceToDepot,
       trainTabular,
       trainQLearning,
       tabularAlgorithmName,
       evaluateTabular,
       greedyAction,
       greedyValidAction,
       heuristicRolloutAction,
       rolloutLookaheadAction,
       trainDqn,
       evaluateDqn,
       greedyActionDqn,
       movingAverage,
       saveHistory,
       loadHistory,
       makeRunDir,
       savePolicy,
       loadPolicy,
       writeSummary,
       plotLearningCurves,
       plotRewardBreakdown,
       plotResourceField,
       plotTrajectory,
       plotVisitHeatmap,
       plotDepotSummary,
       plotRunComparison,
       exportStandardFigures

end
