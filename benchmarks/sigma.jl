using LinearAlgebra, MLJ, SigmaRidgeRegression

@assert realpath(pkgdir(SigmaRidgeRegression)) == realpath(joinpath(@__DIR__, ".."))
BLAS.set_num_threads(1)

# Evaluate the likelihood on the same 100 values of σ as the CV fit.
# V = σ² A, where A = I + sum_g X_g X_g' / (n λ_g).
function marginal(X, y, groups, pilot, grid, nzero)
    n = length(y)
    # On the zero rows A is the identity and the response is zero.
    X = view(X, 1:n-nzero, :)
    y = view(y, 1:n-nzero)
    mom = MomentTunerSetup(pilot.cache)
    blocks = [view(X, :, group_idx(groups, g)) for g in 1:ngroups(groups)]
    kernels = [B * B' for B in blocks]
    beta = zeros(size(X, 2), length(grid))
    ml, gcv = similar(grid), similar(grid)
    t_gcv = 0.0
    for (i, σ) in enumerate(grid)
        λ = get_λs(mom, σ^2)
        A = Matrix{Float64}(I, length(y), length(y))
        for g in eachindex(λ)
            isfinite(λ[g]) && (A .+= kernels[g] ./ (n * λ[g]))
        end
        F = cholesky!(Symmetric(A))
        z = F \ y
        ml[i] = logdet(F) + 2n * log(σ) + dot(y, z) / σ^2
        beta[:, i] .= (X' * z) ./ (n .* group_expand(groups, λ))
        # I - H = inv(A). Exclude the trace calculation from the ML time.
        t_gcv += @elapsed gcv[i] = n * dot(z, z) / (nzero + tr(inv(F)))^2
    end
    (; beta, ml, gcv, t_gcv)
end

function fit_models(X, y, sizes, nzero=0)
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
    r = report(cv)
    grid = r.params
    t_ml = @elapsed path = marginal(X, y, groups, pilot, grid, nzero)
    @assert length(grid) == 100
    @assert isapprox(path.beta[:, argmin(r.loos)], cv.fitresult.coef; rtol=1e-6, atol=1e-8)
    i = argmin(path.ml)
    fits = (("single", t_single, report(pilot).best_param, pilot.fitresult.coef),
            ("sigma_cv", t_cv, r.best_param, cv.fitresult.coef),
            ("sigma_ml", t_single + t_ml - path.t_gcv, grid[i], path.beta[:, i]))
    fits, vcat(grid', r.loos', path.ml', path.gcv', path.beta)
end

function main(dir, n, nzero, sizes)
    p = sum(sizes)
    X, y = open(joinpath(dir, "train.bin")) do io
        read!(io, zeros(n, p)), read!(io, zeros(n))
    end
    println("Julia ", VERSION, ", MLJ ", pkgversion(MLJ), ", SigmaRidgeRegression ",
            pkgversion(SigmaRidgeRegression), " at ", pathof(SigmaRidgeRegression))
    fit_models(X[1:40, 1:32], y[1:40], [16, 16])
    GC.gc()
    fits, path = fit_models(X, y, sizes, nzero)
    @assert all(isfinite, path)
    write(joinpath(dir, "path.bin"), path)
    open(joinpath(dir, "julia.csv"), "w") do io
        for (method, elapsed, param, beta) in fits
            @assert all(isfinite, beta)
            write(joinpath(dir, method * ".bin"), collect(beta))
            println(io, method, ",", elapsed, ",", param, ",")
        end
    end
end

main(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), parse.(Int, ARGS[4:end]))
