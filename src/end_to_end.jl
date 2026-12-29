abstract type AbstractGroupRegressor <: MMI.Deterministic end
abstract type AbstractGroupRidgeRegressor <: AbstractGroupRegressor end


function StatsBase.fit(grp_ridge::AbstractGroupRidgeRegressor, X, Y, grp::GroupedFeatures;
                       intercept = false)
    decomposition = grp_ridge.decomposition
    tuning = _main_hyperparameter_value(grp_ridge)
    nobs = length(Y)
    size(X, 1) == nobs || throw(DimensionMismatch("Expected one response per row of X"))
    size(X, 2) == nfeatures(grp) || throw(DimensionMismatch("Group sizes must sum to the number of columns of X"))
    if decomposition === :default
        decomposition = (nfeatures(grp) <= 4*nobs) ? :cholesky : :woodbury
    end

    _check_penalties(tuning isa MutableNamedTuple ? values(tuning) : tuning, grp, decomposition === :woodbury)
    if decomposition === :cholesky
        pred = CholeskyRidgePredictor(X)
    elseif decomposition === :woodbury
        pred = WoodburyRidgePredictor(X)
    else
        throw(ArgumentError("decomposition must be :default, :cholesky or :woodbury"))
    end
    workspace = BasicGroupRidgeWorkspace(; X, Y, groups = grp, intercept, XtXpΛ_chol = pred)
    StatsBase.fit!(workspace, tuning)
    workspace
end
