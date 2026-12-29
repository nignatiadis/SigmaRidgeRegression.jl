"""
    SigmaRidgeRegressor(; decomposition, groups, σ, center, scale, init_model)

A MLJ model that fits σ-Ridge Regression with `groups` and parameter `σ`.
`center` and `scale` (default `true` for both) control whether the response and
features should be centered and scaled first (make sure that `center=true` if the
model is supposed to have an intercept!). `decomposition` can be one of `:default`,
`:cholesky` or `:woodbury` and determines how the linear system is solved. `init_model`
is the initial model used to define the Method of Moments map from `σ` to `λ`; it defaults
to leave-one-out ridge with a shared penalty across groups. The initial model
must use the same feature groups as `groups`.
"""
Base.@kwdef mutable struct SigmaRidgeRegressor{G,T,M} <:
                           SigmaRidgeRegression.AbstractGroupRidgeRegressor
    decomposition::Symbol = :default
    groups::G
    σ::T = 1.0
    center::Bool = true
    scale::Bool = true
    init_model::M = LooRidgeRegressor(;ridge=SingleGroupRidgeRegressor(
        decomposition = decomposition,
        groups = groups,
        center = center,
        scale = scale,)
    )
end

_main_hyperparameter(::SigmaRidgeRegressor) = :σ
_loo_penalties(m::SigmaRidgeRegressor, cache) = get_λs(cache.mom, abs2(m.σ))
MMI.deep_properties(::Type{<:SigmaRidgeRegressor}) = (:groups,)

function _default_hyperparameter_maximum(model::SigmaRidgeRegressor, fitted_machine)
    sqrt(σ_squared_max(fitted_machine.cache.mom))
end

_default_param_min_ratio(::SigmaRidgeRegressor, fitted_machine) = 1e-3
_default_scale(::SigmaRidgeRegressor, fitted_machine)  = :linear


function MMI.fit(m::SigmaRidgeRegressor, verb::Int, X, y)
    @unpack init_model, decomposition, center, scale, groups = m
    init_machine = MLJ.machine(init_model, X, y)
    fit!(init_machine; verbosity = verb)
    init_workspace = _workspace(init_machine.cache)
    init_workspace.groups.ps == groups.ps || throw(ArgumentError(
        "init_model must use the same feature groups as SigmaRidgeRegressor.groups",
    ))
    mom = MomentTunerSetup(init_workspace)

    σ = m.σ
    λs = SigmaRidgeRegression.get_λs(mom, abs2(σ))

    multiridge = MultiGroupRidgeRegressor(;
        groups=groups,
        λs=λs,
        decomposition = decomposition,
        center = center,
        scale = scale,
    )
    multiridge_machine = MLJ.machine(multiridge, X, y)
    fit!(multiridge_machine; verbosity = verb)

    workspace = multiridge_machine.cache
    cache = (; workspace, mom, multiridge_machine, model = deepcopy(m))

    βs = StatsBase.coef(workspace)
    x_transform = multiridge_machine.fitresult.x_transform
    y_transform = multiridge_machine.fitresult.y_transform
    fitresult = (coef = βs, x_transform = x_transform, y_transform = y_transform)

    # return
    return fitresult, cache, NamedTuple{}()
end


function MMI.update(
    model::SigmaRidgeRegressor,
    verbosity::Int,
    old_fitresult,
    old_cache,
    X,
    y,
)
    if !MMI.is_same_except(model, old_cache.model, :σ)
        return MMI.fit(model, verbosity, X, y)
    end
    @unpack decomposition, center, scale, groups = model

    workspace = old_cache.workspace
    multiridge_machine = old_cache.multiridge_machine
    mom = old_cache.mom

    σ = model.σ
    λs = SigmaRidgeRegression.get_λs(mom, abs2(σ))
    multiridge = MultiGroupRidgeRegressor(;
        groups=groups,
        λs=λs,
        decomposition = decomposition,
        center = center,
        scale = scale,
    )
    multiridge_machine.model = multiridge
    fit!(multiridge_machine; verbosity = verbosity)

    βs = StatsBase.coef(workspace)
    x_transform = multiridge_machine.fitresult.x_transform
    y_transform = multiridge_machine.fitresult.y_transform
    fitresult = (coef = βs, x_transform = x_transform, y_transform = y_transform)
    return fitresult, old_cache, NamedTuple{}()
end

"""
    LooSigmaRidgeRegressor(; kwargs...)

Convenience constructors and type-alias for  `LooRidgeRegressor{<:SigmaRidgeRegressor}`.
Equivalent to `LooRidgeRegressor(;ridge= SigmaRidgeRegressor())` with `kwargs`
passed to both `LooRidgeRegressor` and `SigmaRidgeRegressor`.
"""
const LooSigmaRidgeRegressor =  LooRidgeRegressor{<:SigmaRidgeRegressor}

function LooSigmaRidgeRegressor(;
             tuning = DefaultTuning(),
             rng = Random.GLOBAL_RNG, kwargs...)
             sigma_ridge = SigmaRidgeRegressor(;kwargs...)
    LooRidgeRegressor(;ridge=deepcopy(sigma_ridge), tuning=tuning, rng=rng)
end
