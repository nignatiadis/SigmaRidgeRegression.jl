"""
`AbstractRidgePredictor` is supposed to implement the interface
* `update_λs!`
* `trace_XtX`
* `XtXpΛ_ldiv_XtX`
* `LinearAlgebra.ldiv!`
* `Base.\`
Concrete subtypes available are `CholeskyRidgePredictor` and
`WoodburyRidgePredictor`.
"""
abstract type AbstractRidgePredictor end

"""
Used typically for p < n.
"""
struct CholeskyRidgePredictor{M<:AbstractMatrix,SYM<:Symmetric,C<:Cholesky} <:
       AbstractRidgePredictor
    X::M
    XtX::SYM
    XtXpΛ::SYM
    XtXpΛ_chol::C
end


function CholeskyRidgePredictor(X)
    (n, p) = size(X)
    XtX = Symmetric(X' * X ./ n)
    XtXpΛ = XtX + 1.0 * I
    XtXpΛ_chol = cholesky!(XtXpΛ)
    CholeskyRidgePredictor(X, XtX, XtXpΛ, XtXpΛ_chol)
end

function update_λs!(chol::CholeskyRidgePredictor, groups, λs)
    chol.XtXpΛ .= Symmetric(chol.XtX + Diagonal(group_expand(groups, λs)))
    cholesky!(chol.XtXpΛ)
end

function ldiv!(A, chol::CholeskyRidgePredictor, B)
    ldiv!(A, chol.XtXpΛ_chol, B)
end

function \(chol::CholeskyRidgePredictor, B)
    chol.XtXpΛ_chol \ B
end

function XtXpΛ_ldiv_XtX(chol::CholeskyRidgePredictor)
    chol.XtXpΛ_chol \ chol.XtX
end

function trace_XtX(chol::CholeskyRidgePredictor)
    tr(chol.XtX)
end


"""
Used typically for p >> n and n reasonably small. Requires positive penalties.
"""
struct WoodburyRidgePredictor{M<:AbstractMatrix,S<:SymWoodbury} <:
       SigmaRidgeRegression.AbstractRidgePredictor
    X::M
    wdb::S
end

function WoodburyRidgePredictor(X)
    (n, p) = size(X)
    wdb = SymWoodbury(1.0 * I(p), X', I(n) / n; allocatetmp = true)
    WoodburyRidgePredictor(X, wdb)
end



function update_λs!(wbpred::WoodburyRidgePredictor, groups, λs)
    wdb = wbpred.wdb
    n = size(wdb.D, 1)
    A = Diagonal(group_expand(groups, λs))
    wdb.A .= A
    wdb.Dp .= inv(cholesky(Symmetric(n * I + wdb.B' * (A \ wdb.B))))
end


function ldiv!(A::AbstractVector, wbpred::WoodburyRidgePredictor, B::AbstractVector)
    ldiv!(A, wbpred.wdb, B)
end

function ldiv!(A::AbstractMatrix, wbpred::WoodburyRidgePredictor, B::AbstractMatrix)
    for j in axes(B, 2)
        ldiv!(view(A, :, j), wbpred.wdb, view(B, :, j))
    end
    A
end

function \(wbpred::WoodburyRidgePredictor, B)
    wbpred.wdb \ B
end


function XtXpΛ_ldiv_XtX(wbpred::WoodburyRidgePredictor)
    n = size(wbpred.X, 1)
    (wbpred.wdb \ wbpred.X') * wbpred.X ./ n
end

function trace_XtX(wbpred::WoodburyRidgePredictor)
    n = size(wbpred.X, 1)
    sum(abs2, wbpred.X) / n
end

Base.@kwdef mutable struct BasicGroupRidgeWorkspace{
    CP<:AbstractRidgePredictor,
    M<:AbstractMatrix,
    V<:AbstractVector,
}
    X::M
    Y::V
    groups::GroupedFeatures
    intercept::Bool = false
    n::Integer = size(X, 1)
    p::Integer = size(X, 2)
    λs::V = ones(groups.num_groups)
    XtY::V = X' * Y ./ n
    XtXpΛ_chol::CP = CholeskyRidgePredictor(X)
    XtXpΛ_div_Xt::M = (XtXpΛ_chol \ X') ./ n
    β_curr::V = XtXpΛ_chol \ XtY
    leverage_store::V = zeros(n)
    Y_hat::V = X * β_curr
    cache = nothing
end



ngroups(rdg::BasicGroupRidgeWorkspace) = ngroups(rdg.groups)

# StatsBase.jl interace
coef(rdg::BasicGroupRidgeWorkspace) = rdg.β_curr
islinear(rdg::BasicGroupRidgeWorkspace) = true
leverage(rdg::BasicGroupRidgeWorkspace) = rdg.leverage_store
modelmatrix(rdg::BasicGroupRidgeWorkspace) = rdg.X
predict(rdg::BasicGroupRidgeWorkspace, X) = X * coef(rdg)
response(rdg::BasicGroupRidgeWorkspace) = rdg.Y


function loo_error(rdg::BasicGroupRidgeWorkspace)
    mean(abs2.((rdg.Y .- rdg.Y_hat) ./ (1.0 .- rdg.leverage_store)))
end

function loo_error(rdg::BasicGroupRidgeWorkspace{<:WoodburyRidgePredictor})
    _woodbury_loo(rdg, rdg.XtXpΛ_chol.wdb.Dp)
end

function _woodbury_loo(rdg, P)
    # I - H = nP. The factor n cancels, and neither residuals nor diagonal
    # entries need to be obtained by subtracting nearly equal numbers.
    if rdg.intercept
        u = vec(sum(P; dims=2))
        P = P - u * u' / sum(u)
    end
    sum(abs2, (P * rdg.Y) ./ diag(P)) / rdg.n
end

function _kernel_loo(rdg, kernels, λs)
    _check_penalties(λs, rdg.groups, true)
    # XΛ⁻¹X' = sum_g X_g X_g' / λ_g. Only the weights change along the path.
    A = Matrix{eltype(rdg.X)}(rdg.n * I, rdg.n, rdg.n)
    for g in eachindex(kernels)
        isfinite(λs[g]) && (A .+= kernels[g] ./ λs[g])
    end
    _woodbury_loo(rdg, inv(cholesky!(Symmetric(A))))
end

function mse_ridge(rdg::BasicGroupRidgeWorkspace, X_test, Y_test)
    mean(abs2.(Y_test - X_test * rdg.β_curr))
end


function _ridge_fit!(rdg, pred::CholeskyRidgePredictor)
    ldiv!(rdg.β_curr, pred, rdg.XtY)
    ldiv!(rdg.XtXpΛ_div_Xt, pred, rdg.X')
    rdg.XtXpΛ_div_Xt ./= rdg.n
end

function _ridge_fit!(rdg, pred::WoodburyRidgePredictor)
    # (X'X + nΛ)⁻¹X' = Λ⁻¹X'(nI + XΛ⁻¹X')⁻¹.
    # The general Woodbury solve loses precision for small penalties.
    mul!(rdg.XtXpΛ_div_Xt, rdg.X', pred.wdb.Dp)
    ldiv!(pred.wdb.A, rdg.XtXpΛ_div_Xt)
    mul!(rdg.β_curr, rdg.XtXpΛ_div_Xt, rdg.Y)
end

function _check_penalties(λs, groups, woodbury)
    if !(λs isa Number) && length(λs) != ngroups(groups)
        throw(DimensionMismatch("Expected one penalty per group"))
    end
    all(λ -> λ >= 0, λs) || throw(ArgumentError("Ridge penalties must be nonnegative"))
    if woodbury && any(iszero, λs)
        throw(ArgumentError("Woodbury requires positive penalties"))
    end
end

function StatsBase.fit!(rdg::BasicGroupRidgeWorkspace, λs)
    λs = isa(λs, MutableNamedTuple) ? collect(values(λs)) : λs
    _check_penalties(λs, rdg.groups, rdg.XtXpΛ_chol isa WoodburyRidgePredictor)
    rdg.λs .= λs
    update_λs!(rdg.XtXpΛ_chol, rdg.groups, λs)
    _ridge_fit!(rdg, rdg.XtXpΛ_chol)
    mul!(rdg.Y_hat, rdg.X, rdg.β_curr)
    _prod_diagonals!(rdg.leverage_store, rdg.X, rdg.XtXpΛ_div_Xt)
    # Centering fits an unpenalized intercept, orthogonal to the centered columns.
    if rdg.intercept
        rdg.leverage_store .+= 1 / rdg.n
    end
    loo_error(rdg)
end


"""
    λωλας_λ(rdg; multiplier=0.1)

Implements the Panagiotis Lolas rule of thumb for picking an optimal λ.
"""
function λωλας_λ(rdg; multiplier = 0.1)
    multiplier * rdg.p^2 / rdg.n / trace_XtX(rdg.XtXpΛ_chol) #TODO 2s
end

#function max_σ_squared(rdg)
#   mean(abs2, rdg.Y)
#end





# Tuning through Moment Fitting



Base.@kwdef struct MomentTunerSetup{
    IV<:AbstractVector,
    FV<:AbstractVector,
    FM<:AbstractMatrix,
}
    ps::IV
    n::Integer
    beta_norms_squared::FV
    N_norms_squared::FV
    M_squared::FM
end

function _moment_blocks(rdg::BasicGroupRidgeWorkspace, indices)
    M = XtXpΛ_ldiv_XtX(rdg.XtXpΛ_chol)
    # Row g predicts the squared norm of the fitted coefficients in group g.
    [sum(abs2, view(M, g, h)) for g in indices, h in indices]
end

function _moment_blocks(rdg::BasicGroupRidgeWorkspace{<:WoodburyRidgePredictor}, indices)
    # M_gh = N_g X_h. Compute its squared norm as tr(X_h' N_g' N_g X_h)
    # without forming a p by p matrix, even when there are many groups.
    X = rdg.X
    tmp = similar(X)
    M_squared = zeros(eltype(X), length(indices), length(indices))
    for (g, rows) in enumerate(indices)
        N_g = view(rdg.XtXpΛ_div_Xt, rows, :)
        mul!(tmp, N_g' * N_g, X)
        for (h, cols) in enumerate(indices)
            M_squared[g, h] = dot(view(X, :, cols), view(tmp, :, cols))
        end
    end
    M_squared
end

function MomentTunerSetup(rdg::BasicGroupRidgeWorkspace)
    grps = rdg.groups
    n = rdg.n
    ps = grps.ps
    indices = [group_idx(grps, g) for g in 1:ngroups(grps)]
    beta_norms_squared = group_summary(grps, rdg.β_curr, x -> sum(abs2, x))
    N_matrix = rdg.XtXpΛ_div_Xt # N from the paper divided by sqrt(n)
    N_norms_squared = [sum(abs2, view(N_matrix, g, :)) for g in indices]
    M_squared = _moment_blocks(rdg, indices)
    MomentTunerSetup(
        ps = ps,
        n = n,
        beta_norms_squared = beta_norms_squared,
        N_norms_squared = N_norms_squared,
        M_squared = M_squared,
    )

end

function σ_squared_max(mom::MomentTunerSetup)
    u = mom.beta_norms_squared
    v = mom.N_norms_squared
    # A group of constant centered columns contributes neither signal nor noise.
    maximum((u[i] / v[i] for i in eachindex(v) if v[i] > 0); init = zero(eltype(u)))
end

function get_αs_squared(mom::MomentTunerSetup, σ_squared)
    rhs = mom.beta_norms_squared .- σ_squared .* mom.N_norms_squared
    α_sq_by_p = vec(nonneg_lsq(mom.M_squared, rhs; alg = :fnnls)) #  mom.M_squared\rhs\
    α_sq_by_p .* mom.ps
end

function get_λs(mom::MomentTunerSetup, σ_squared)
    αs_squared = get_αs_squared(mom, σ_squared)
    γs = mom.ps ./ mom.n
    σ_squared .* γs ./ αs_squared
end

function sigma_squared_path(
    rdg::BasicGroupRidgeWorkspace,
    mom::MomentTunerSetup,
    σs_squared,
)

    n_σs = length(σs_squared)
    n_groups = ngroups(rdg)
    loos_hat = zeros(n_σs)
    λs = zeros(n_σs, n_groups)
    βs = zeros(n_σs, rdg.groups.p)
    for (i, σ_squared) in enumerate(σs_squared)
        λs_tmp = get_λs(mom, σ_squared)
        λs[i, :] = λs_tmp
        loos_hat[i] = fit!(rdg, λs_tmp)
        βs[i, :] = rdg.β_curr
    end
    (λs = λs, loos = loos_hat, βs = βs)
end
