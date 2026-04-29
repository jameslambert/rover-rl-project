# convert parsed toml to property access
function toNamedTuple(x)
    x isa Dict || return x
    return (; (Symbol(k) => toNamedTuple(v) for (k, v) in x)...)
end

# convert config values back to dictionaries
function toDict(x)
    x isa NamedTuple || return x
    return Dict{String, Any}(String(k) => toDict(v) for (k, v) in pairs(x))
end

# merge nested config patches
function mergeDicts(base::Dict, patch::Dict)
    out = Dict{String, Any}(String(k) => deepcopy(v) for (k, v) in base)
    for (k, v) in patch
        if haskey(out, k) && out[k] isa Dict && v isa Dict
            out[k] = mergeDicts(out[k], v)
        else
            out[k] = v
        end
    end
    return out
end

# load toml into property style config
loadConfig(path::AbstractString) = toNamedTuple(TOML.parsefile(path))

# override config values for tests
function patchConfig(cfg::NamedTuple, patch::Dict)
    return toNamedTuple(mergeDicts(toDict(cfg), patch))
end
