const REG_MODELS =  (
    SigmaRidgeRegressor,
    SingleGroupRidgeRegressor,
    MultiGroupRidgeRegressor,
    LooRidgeRegressor,
)

_path(M) =  "SigmaRidgeRegression.$(MMI.name(M))"
_human_name(::Type{<:SigmaRidgeRegressor}) = "σ-Ridge regression"
_human_name(::Type{<:SingleGroupRidgeRegressor}) = "Vanilla ridge regression"
_human_name(::Type{<:MultiGroupRidgeRegressor}) = "Group-regularized ridge regression"
_human_name(::Type{<:LooRidgeRegressor}) = "Ridge regressor tuned by leave-one-out cross-validation"

MMI.metadata_pkg.(
    REG_MODELS,
    package_name = "SigmaRidgeRegression",
    package_uuid = "e566bdc2-f852-4ed0-870a-7389015b131d",
    package_url = "https://github.com/nignatiadis/SigmaRidgeRegression.jl",
    is_pure_julia = true,
    package_license = "MIT",
    is_wrapper = false,
)

for M in REG_MODELS
    MMI.metadata_model(M,
        input_scitype=MMI.Table(MMI.Continuous),
        target_scitype=AbstractVector{MMI.Continuous},
        supports_weights=false,
        human_name=_human_name(M),
        load_path=_path(M))
end
