using LinearAlgebra, MLJ, SigmaRidgeRegression

@assert realpath(pkgdir(SigmaRidgeRegression)) == realpath(joinpath(@__DIR__, ".."))
BLAS.set_num_threads(1)

# Evaluate the likelihood on the same 100 values of σ as the CV fit.
# V = σ² A, where A = I + sum_g X_g X_g' / (n λ_g).
function marginal(X, y, groups, pilot, grid)
    n = length(y)
    mom = MomentTunerSetup(pilot.cache)
    blocks = [view(X, :, group_idx(groups, g)) for g in 1:ngroups(groups)]
    kernels = [B * B' for B in blocks]
    best = Inf
    beta = zeros(size(X, 2))
    selected = NaN
    for σ in grid
        λ = get_λs(mom, σ^2)
        A = Matrix{Float64}(I, n, n)
        for g in eachindex(λ)
            isfinite(λ[g]) && (A .+= kernels[g] ./ (n * λ[g]))
        end
        F = cholesky!(Symmetric(A))
        z = F \ y
        loss = logdet(F) + 2n * log(σ) + dot(y, z) / σ^2
        if loss < best
            best, selected = loss, σ
            beta .= (X' * z) ./ (n .* group_expand(groups, λ))
        end
    end
    @assert isfinite(selected)
    beta, selected
end

function fit_models(X, y, sizes)
    groups = GroupedFeatures(sizes)
    single = LooRidgeRegressor(ridge=SingleGroupRidgeRegressor(; groups, center=false, scale=false))
    sigma = LooSigmaRidgeRegressor(; groups, center=false, scale=false)
    function train(model)
        m = machine(model, MLJ.table(X), y)
        fit!(m; verbosity=0)
        m
    end
    t_single = @elapsed pilot = train(single)
    t_cv = @elapsed cv = train(sigma)
    grid = report(cv).params
    t_ml = @elapsed beta, σ = marginal(X, y, groups, pilot, grid)
    @assert length(grid) == 100
    if σ == report(cv).best_param
        @assert beta ≈ cv.fitresult.coef
    end
    (("single", t_single, report(pilot).best_param, pilot.fitresult.coef),
     ("sigma_cv", t_cv, report(cv).best_param, cv.fitresult.coef),
     ("sigma_ml", t_single + t_ml, σ, beta))
end

function main(dir, n, sizes)
    p = sum(sizes)
    X, y = open(joinpath(dir, "train.bin")) do io
        read!(io, zeros(n, p)), read!(io, zeros(n))
    end
    println("Julia ", VERSION, ", MLJ ", pkgversion(MLJ), ", SigmaRidgeRegression ",
            pkgversion(SigmaRidgeRegression), " at ", pathof(SigmaRidgeRegression))
    fit_models(X[1:40, 1:32], y[1:40], [16, 16])
    GC.gc()
    open(joinpath(dir, "julia.csv"), "w") do io
        for (method, elapsed, param, beta) in fit_models(X, y, sizes)
            @assert all(isfinite, beta)
            write(joinpath(dir, method * ".bin"), collect(beta))
            println(io, method, ",", elapsed, ",", param, ",")
        end
    end
end

main(ARGS[1], parse(Int, ARGS[2]), parse.(Int, ARGS[3:end]))
