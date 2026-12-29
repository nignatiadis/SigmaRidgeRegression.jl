using SigmaRidgeRegression
using Test
using Random
import StatsBase

@testset "Common penalties and omitted groups" begin
    γs = [0.3, 0.4, 0.5]
    αs = [1.0, 2.0, 3.0]
    @test optimal_single_λ_risk(ones(3), γs, αs) ≈
          optimal_risk([1.0], [sum(γs)], [sqrt(sum(abs2, αs))])

    γs = [0.5, 0.5]
    αs = [2.0, 1.0]
    hs = spectrum.([IdentityCovarianceDesign(p=5), UniformScalingCovarianceDesign(p=5, scaling=2.0)])
    # Omitting group 2 increases noise variance from one to three.
    @test SigmaRidgeRegression.optimal_ignore_second_group_λs(γs, αs, hs[2]) == [3/8, Inf]
    @test optimal_ignore_second_group_risk(hs, γs, αs) ≈ 3 * optimal_risk([1.0], [0.5], [2/sqrt(3)])
    @test SigmaRidgeRegression.risk_formula(hs, γs, αs, [Inf, Inf]) == 7
    @test SigmaRidgeRegression.r_squared(hs, γs, αs, [Inf, Inf]) == 0
end

ar1_design = BlockCovarianceDesign([
    AR1Design(;ρ=0.8),
    AR1Design(;ρ=0.5)])

id_design = BlockCovarianceDesign([
        IdentityCovarianceDesign(),
        IdentityCovarianceDesign()])

grp1 = GroupedFeatures([2000,4000])
grp2 = GroupedFeatures([800,500])

for grp in [grp1; grp2]
    for _design in [ar1_design; id_design]
        _design = set_groups(_design, grp)
        _n = 2000
        _γs = grp.ps ./ _n
        _λs = [2.0; 0.4]

        _αs = [1.0; 7.0]

        theory_risk = @show SigmaRidgeRegression.risk_formula(spectrum.(_design.blocks), _γs, _αs, _λs)


        _ridge_sim = GroupRidgeSimulationSettings(;
            groups=grp,
            ntrain=_n,
            ntest=20_000,
            Σ=_design,
            response_model=RandomLinearResponseModel(; αs=_αs, grp=grp),
        )
        Random.seed!(1)


        _sim_res = simulate(_ridge_sim)
        _X_train = _sim_res.X[_sim_res.resampling_idx[1][1],:]
        _Y_train = _sim_res.Y[_sim_res.resampling_idx[1][1]]

        _X_test = _sim_res.X[_sim_res.resampling_idx[1][2],:]
        _Y_test = _sim_res.Y[_sim_res.resampling_idx[1][2]]

        workspace = StatsBase.fit(
            MultiGroupRidgeRegressor(; groups=grp, λs=_λs, center=false, scale=false),
            _X_train,
            _Y_train,
            grp,
        )
        # Average over effects/noise instead of relying on one RNG-dependent
        # realization. Reuse the factorization: the design and penalties are fixed.
        risks = [mse_ridge(workspace, _X_test, _Y_test)]
        for _ in 1:15
            β = random_betas(grp, _αs)
            ytrain = _X_train * β + randn(_n)
            βhat = workspace.XtXpΛ_chol \ (_X_train' * ytrain / _n)
            # Integrate out independent unit-variance test noise exactly.
            push!(risks, 1 + sum(abs2, _X_test * (βhat - β)) / size(_X_test, 1))
        end
        @test sum(risks) / length(risks) ≈ theory_risk atol = 1.0
    end
end
