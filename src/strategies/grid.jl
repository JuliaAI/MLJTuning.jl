const ParameterName=Union{Symbol,Expr}

"""
    Grid(; goal=nothing, resolution=10, rng=Random.GLOBAL_RNG, shuffle=true)

Instantiate a Cartesian grid-based hyperparameter tuning strategy. The
number of points in each numeric dimension is given by `resolution` or,
if `goal` is specified, is chosen so that the total number of grid
points is as large as possible without exceeding `goal`.

`NominalRange`s, i.e. those specified using `values=...`, are not affected
by `goal` or `resolution`: all their `values` are always included in the
grid.


### Supported ranges:

A single one-dimensional range or vector of one-dimensioinal ranges
can be specified. Specifically, in `Grid` search, the `range` field
of a `TunedModel` instance can be:

- A single one-dimensional range - ie, `ParamRange` object - `r`, or
  pair of the form `(r, res)` where `res` specifies a resolution to
  override the default `resolution`.

- Any vector of objects of the above form

Two elements of a `range` vector may share the same `field` attribute,
with the effect that their grids are combined, as in Example 3 below.

`ParamRange` objects are constructed using the `range` method.


Example 1:

    range(model, :hyper1, lower=1, origin=2, unit=1)

Example 2:

    [(range(model, :hyper1, lower=1, upper=10), 15),
      range(model, :hyper2, lower=2, upper=4),
      range(model, :hyper3, values=[:ball, :tree])]

Example 3:

    # a range generating the grid `[1, 2, 10, 20, 30]` for `:hyper1`:
    [range(model, :hyper1, values=[1, 2]),
     (range(model, :hyper1, lower= 10, upper=30), 3)]

Note: All the `field` values of the `ParamRange` objects (`:hyper1`,
`:hyper2`, `:hyper3` in the preceding example) must refer to field
names a of single model (the `model` specified during `TunedModel`
construction).


### Algorithm

This is a standard grid search, with the following specifics:

- All `values` of each `NominalRange` are always used.

- If `goal` is unspecified, each `NumericRange` uses its own resolution,
  if given, and the default `resolution` otherwise.

- If `goal` is specified, all resolutions are ignored, and the same
  resolution is applied to every `NumericRange`. This is the largest one
  for which the total number of grid points does not exceed `goal`.
  (This assumes no field appears twice in the `range` vector.)

For example, with two numeric ranges and one nominal range with 3
values, `goal=50` gives a 4 x 4 x 3 grid, which has 48 points.

In all cases the models generated are shuffled using `rng`, unless
`shuffle=false`.

See also [`TunedModel`](@ref), [`range`](@ref).

"""
mutable struct Grid <: TuningStrategy
    goal::Union{Nothing,Int}
    resolution::Int
    shuffle::Bool
    rng::Random.AbstractRNG
end

# Constructor with keywords
Grid(; goal=nothing, resolution=10, shuffle=true,
     rng=Random.GLOBAL_RNG) =
    Grid(goal, resolution, MLJBase.shuffle_and_rng(shuffle, rng)...)

isnumeric(::Any) = false
isnumeric(::NumericRange) = true

ERR_TOO_LOW(Π, n) = ArgumentError(
    "The specified `goal` cannot be met, as ignoring `NumericRange`s "*
        "already leads to a $Π-point grid. Try increasing the `goal` to at least $(Π*2^n)."
)

const ERR_TOO_LOW2(Π, n) = ArgumentError(
    "The specified `goal` cannot be met, as it would require `NumericRange` resolutions "*
        "to be 1, but they must be at least 2. "*
        "Try increasing the `goal` to at least $(Π*2^n)."
)

# To replace resolutions for numeric ranges with goal-adjusted ones if
# a goal is specified:
adjusted_resolutions(::Nothing,  ranges, resolutions) = resolutions
function adjusted_resolutions(goal, ranges, resolutions)
    # get the product Π of the lengths of the NominalRanges:
    len(::NumericRange) = 1
    len(r::NominalRange) = length(r.values)
    Π = prod(len.(ranges))

    n_numeric = sum(isnumeric.(ranges))

    # edge cases:
    goal ≥ Π || throw(ERR_TOO_LOW(Π, n_numeric))
    n_numeric == 0 && return resolutions

    # compute new uniform resolution:
    goal_numeric = goal/Π
    uniform_candidate = floor(Int, goal_numeric^(1/n_numeric))

    # finite precision arithmetic can lead to under/over estimates, so:
    up = uniform_candidate + 1
    down = uniform_candidate - 1
    uniform = Π*uniform_candidate^n_numeric > goal ? down :
        Π*up^n_numeric ≤ goal ? up : uniform_candidate
    uniform > 1 || throw(ERR_TOO_LOW2(Π, n_numeric))
    return  map(eachindex(resolutions)) do j
        isnumeric(ranges[j]) ? uniform : resolutions[j]
    end
end

# For deciding scale for duplicated fields:
_merge(s1, s2) = (s1 == :none ? s2 : s1)

function fields_iterators_and_scales(ranges, resolutions)

    # following could have non-unique entries:
    fields = map(r -> r.field, ranges)

    iterator_given_field = Dict{Union{Symbol,Expr},Vector}()
    scale_given_field = Dict{Union{Symbol,Expr},Any}()
    for i in eachindex(ranges)
        fld = fields[i]
        r = ranges[i]
        if haskey(iterator_given_field, fld)
            iterator_given_field[fld] =
                vcat(iterator_given_field[fld], iterator(r, resolutions[i]))
            scale_given_field[fld] =
                _merge(scale_given_field[fld], scale(r))
        else
            iterator_given_field[fld] = iterator(r, resolutions[i])
            scale_given_field[fld] = scale(r)
        end
    end
    fields = unique(fields)
    iterators = map(fld->iterator_given_field[fld], fields)
    scales = map(fld->scale_given_field[fld], fields)

    return fields, iterators, scales

end

function setup(tuning::Grid, model, user_range, n, verbosity)
    ranges, resolutions =
        process_grid_range(user_range, tuning.resolution, verbosity)

    resolutions = adjusted_resolutions(tuning.goal, ranges, resolutions)

    fields, iterators, parameter_scales =
        fields_iterators_and_scales(ranges, resolutions)

    if tuning.shuffle
        models = grid(tuning.rng, model, fields, iterators)
    else
        models = grid(model, fields, iterators)
    end

    state = (models=models,
             fields=fields,
             parameter_scales=parameter_scales,
             models_delivered=false)

    return state

end

# models returns all models on first call:
function MLJTuning.models(tuning::Grid,
                          model,
                          history,
                          state,
                          n_remaining,
                          verbosity)
    state.models_delivered && return nothing, state
    state = (models=state.models,
             fields=state.fields,
             parameter_scales=state.parameter_scales,
             models_delivered=true)
    return state.models, state
end

tuning_report(tuning::Grid, history, state) =
    (plotting = plotting_report(state.fields, state.parameter_scales, history),)

function default_n(tuning::Grid, user_range)

    ranges, resolutions =
        process_grid_range(user_range, tuning.resolution, -1)

    resolutions = adjusted_resolutions(tuning.goal, ranges, resolutions)

    fields, iterators, parameter_scales =
        fields_iterators_and_scales(ranges, resolutions)

    return prod(length.(iterators))

end
