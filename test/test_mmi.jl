using MLJLinearModels
using MLJ
using MLJModelInterface
using SigmaRidgeRegression
using Test
using Random
using Plots
import StatsBase
const MMI = MLJModelInterface



# Mostly here to check implementation.





# Let us first test if the code works for a single predictor

single_group_ridge_reg = SingleGroupRidgeRegressor(decomposition=:cholesky, λ=0.0, center=false, scale=false)
single_group_ridge_reg_woodbury = SingleGroupRidgeRegressor(decomposition=:woodbury, λ=0.0, center=false, scale=false)
# MLJLinearModels >= 0.6 scales the penalty by n with this option, matching
# our objective ||Y - Xβ||²/(2n) + λ||β||²/2. Earlier versions required n * λ.
mljlm_ridge = RidgeRegressor(lambda=0.0, fit_intercept=false,
                           scale_penalty_with_samples=true)

Random.seed!(1)
n = 100
p = 80
X = randn(n, p)
Xtable = MLJ.table(X);
βs = randn(p)./sqrt(p)
Y = X*βs .+ randn(n)
grps = GroupedFeatures([p]);

single_group_ridge_machine = machine(single_group_ridge_reg, Xtable, Y)
single_group_ridge_woodbury_machine = machine(single_group_ridge_reg_woodbury, Xtable, Y)
mljlm_ridge_machine = machine(mljlm_ridge, Xtable, Y)

fit!(single_group_ridge_machine)
@show "woodbury does not handle lamdbda =0 right now"
@test_broken fit!(single_group_ridge_woodbury_machine)#cannot handle 0.0

fit!(mljlm_ridge_machine)

@test predict(single_group_ridge_machine) ≈ predict(mljlm_ridge_machine)

single_group_ridge_machine.model.λ = 1.0
single_group_ridge_woodbury_machine.model.λ = 1.0
mljlm_ridge_machine.model.lambda = 1.0

fit!(single_group_ridge_machine)
fit!(single_group_ridge_woodbury_machine)
fit!(mljlm_ridge_machine)

@test predict(single_group_ridge_machine) ≈ predict(mljlm_ridge_machine)
@test predict(single_group_ridge_machine) ≈ predict(single_group_ridge_woodbury_machine)



# check above with scaling/centering

for scale in [false]
     for decomposition in [:cholesky; :woodbury]
          @show scale, decomposition
          Yshift = Y .+ 10.0
          Y_center = Yshift .- mean(Yshift)
          X_center_transform = StatsBase.fit(StatsBase.ZScoreTransform, X; dims=1,scale=scale, center=true)
          X_center = StatsBase.transform(X_center_transform, X)

          single_group_ridge_reg_centered = SingleGroupRidgeRegressor(decomposition=decomposition, λ=1.0, center=true, scale=scale)
          single_group_ridge_reg_centered_machine = machine(single_group_ridge_reg_centered, Xtable, Yshift)
          fit!(single_group_ridge_reg_centered_machine)

          single_group_ridge_reg_tmp = SingleGroupRidgeRegressor(decomposition=decomposition, λ=1.0, center=false, scale=false)
          single_group_ridge_machine_centered_data =  machine(single_group_ridge_reg_tmp, MLJ.table(X_center), Y_center)
          fit!(single_group_ridge_machine_centered_data)

          @test predict(single_group_ridge_reg_centered_machine) == predict(single_group_ridge_machine_centered_data) .+ mean(Yshift)
     end
end


# Start checking LOOCVRidgeRegressor

loocv_ridge = LooRidgeRegressor(; ridge=SingleGroupRidgeRegressor(;scale=false, center=false))
loocv_ridge_machine = machine(loocv_ridge, Xtable, Y)
@time fit!(loocv_ridge_machine)

λ_max = report(loocv_ridge_machine).param_max
λ_range = report(loocv_ridge_machine).param_range

## Compare against brute froce predictions
loocv_ridge_bruteforce = TunedModel(model = single_group_ridge_reg,
                                    tuning = Grid(resolution=loocv_ridge.tuning.resolution),
                                    resampling=  CV(nfolds=n),
                                    measure = l2,
                                    range = λ_range)

loocv_ridge_bruteforce_machine = machine(loocv_ridge_bruteforce, Xtable,Y)
@time fit!(loocv_ridge_bruteforce_machine)
loos_brute = [h.measurement[1] for h in report(loocv_ridge_bruteforce_machine).history]
λs_brute = [h.model.λ for h in report(loocv_ridge_bruteforce_machine).history]

plot(λs_brute, loos_brute; seriestype=:scatter, xscale=:log10)
plot!(report(loocv_ridge_machine).params, report(loocv_ridge_machine).loos)

@test report(loocv_ridge_machine).best_param ≈ report(loocv_ridge_bruteforce_machine).best_model.λ
@test loocv_ridge_machine.fitresult.coef == loocv_ridge_bruteforce_machine.fitresult.fitresult.coef

@test predict(loocv_ridge_machine) == predict(loocv_ridge_bruteforce_machine)

Xnew = MLJ.table(randn(10, p));
@test predict(loocv_ridge_machine, Xnew) == predict(loocv_ridge_bruteforce_machine, Xnew)

## visualize
plot(report(loocv_ridge_machine).params, report(loocv_ridge_machine).loos, xscale=:log10, label="loo shortcut")
vline!([report(loocv_ridge_machine).best_param])
single_ridge_cv_curve_loo = learning_curve(single_group_ridge_machine, range=λ_range, resampling=CV(nfolds=n), measure=l2)
plot!(single_ridge_cv_curve_loo.parameter_values,
     single_ridge_cv_curve_loo.measurements,
     xlab=single_ridge_cv_curve_loo.parameter_name,
     xscale=single_ridge_cv_curve_loo.parameter_scale,
     label = "LOO brute force")

# Let us also try with other number of folds

single_ridge_cv = TunedModel(model = single_group_ridge_reg,
                             tuning = Grid(resolution=100),
                             resampling=  CV(nfolds=5),
                             measure = l2,
                             range = λ_range)

single_ridge_cv_machine = machine(single_ridge_cv, Xtable, Y)

single_ridge_cv_curve_5fold = learning_curve(single_group_ridge_machine, range=λ_range, resampling=CV(nfolds=5), measure=l2)


plot!(single_ridge_cv_curve_5fold.parameter_values,
     single_ridge_cv_curve_5fold.measurements,
     xlab=single_ridge_cv_curve_5fold.parameter_name,
     xscale=single_ridge_cv_curve_5fold.parameter_scale,
     label = "5-fold",
     ylab = "CV estimate of RMS error")

tmp_eval = evaluate!(single_group_ridge_machine, resampling=CV(nfolds=n), measure=l2)
# Each CV fit normalizes the loss by n-1. The shortcut uses the full design,
# so match the unnormalized penalty and avoid reading the last fold's cache.
shortcut_model = deepcopy(single_group_ridge_machine.model)
shortcut_model.λ *= (n - 1) / n
shortcut_machine = machine(shortcut_model, Xtable, Y)
fit!(shortcut_machine; verbosity=0)
@test tmp_eval.measurement[1] ≈ loo_error(shortcut_machine.cache)



# Check multiridge

multiridge = MultiGroupRidgeRegressor(;groups=GroupedFeatures([30;50]), center=false, scale=false)
loocv_multiridge = LooRidgeRegressor(ridge=multiridge, tuning=SigmaRidgeRegression.DefaultTuning(resolution=10))

loocv_multiridge_mach = machine(loocv_multiridge, Xtable, Y)
fit!(loocv_multiridge_mach)

multiridge_ranges = report(loocv_multiridge_mach).param_range
multiridge_loo_bruteforce = TunedModel(model=multiridge,
                                       resampling=CV(nfolds=n),
                                       tuning=Grid(resolution=loocv_multiridge.tuning.resolution),
                                       range=multiridge_ranges,
                                       measure=l2)

multiridge_loo_bruteforce_machine = machine(multiridge_loo_bruteforce, Xtable, Y)
fit!(multiridge_loo_bruteforce_machine)
@test values(report(multiridge_loo_bruteforce_machine).best_model.λs) == values(report(loocv_multiridge_mach).best_param)
@test predict(multiridge_loo_bruteforce_machine) == predict(loocv_multiridge_mach)


# test SigmaRidgeRegression

groups = GroupedFeatures([30;50])
sigmaridge = SigmaRidgeRegressor(;groups=groups, σ=1.0, scale=false, center=false)

sigmaridge_machine = machine(sigmaridge, Xtable, Y)
fit!(sigmaridge_machine)

sigmaridge_machine.cache.workspace.λs
predict(sigmaridge_machine)

loo_sigmaridge = LooRidgeRegressor(;ridge=sigmaridge, tuning=DefaultTuning(scale=:linear))
loo_sigmaridge_machine = machine(loo_sigmaridge, Xtable, Y)
fit!(loo_sigmaridge_machine)
σs = report(loo_sigmaridge_machine).params
loo_σs = report(loo_sigmaridge_machine).loos

plot(σs, loo_σs)
report(loo_sigmaridge_machine).best_param
report(loo_sigmaridge_machine).best_λs
λ_path  =  vcat(report(loo_sigmaridge_machine).λs'...)
plot(σs, λ_path,xlim=(0,1.5), ylim=(0,20))
