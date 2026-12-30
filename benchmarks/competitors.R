args <- commandArgs(trailingOnly=TRUE)
seed <- as.integer(args[1])
zeros <- as.integer(args[2])
dir <- args[3]
n <- as.integer(args[4])
sizes <- as.integer(args[-(1:4)])
p <- sum(sizes)
.libPaths(c(".Rlibrary", .libPaths()))
suppressPackageStartupMessages({library(multiridge); library(adelie)})
stopifnot(packageVersion("multiridge") == "1.11", packageVersion("adelie") == "1.0.10")
cat(R.version.string, "multiridge", as.character(packageVersion("multiridge")),
    "mgcv", as.character(packageVersion("mgcv")), "adelie", as.character(packageVersion("adelie")), "\n")

data <- readBin(file.path(dir, "train.bin"), "double", n*p+n)
X <- matrix(data[seq_len(n*p)], n)
y <- tail(data, n)
foldid <- scan(file.path(dir, "folds.txt"), integer(), quiet=TRUE)
stopifnot(length(data) == n*p+n, length(foldid) == n, all(table(foldid) == n/5))
clock <- function() proc.time()[["elapsed"]]

fit <- function(X, y, sizes, foldid, save=FALSE) {
    k <- length(sizes)
    starts <- cumsum(c(1L, head(sizes, -1)))
    folds <- split(seq_along(foldid), foldid)
    record <- function(method, seconds, beta, parameter="", code="") {
        if (save) {
            if (!is.null(beta)) {
                stopifnot(length(beta) == ncol(X), all(is.finite(beta)))
                writeBin(as.double(beta), file.path(dir, paste0(method, ".bin")))
            }
            cat(paste(method, seconds, parameter, code, sep=","), "\n",
                file=file.path(dir, "r.csv"), append=TRUE, sep="")
        }
    }
    t <- clock()
    blocks <- Map(function(i, s) X[, i:(i+s-1), drop=FALSE], starts, sizes)
    XX <- lapply(blocks, tcrossprod)
    initial <- fastCV2(XXblocks=XX, Y=y, model="linear", intercept=FALSE, traceCV=FALSE)$lambdas
    init_time <- clock() - t
    stopifnot(length(initial) == k, all(is.finite(initial)), all(initial > 0))
    check_ml <- function(K, pen, v, score, beta) {
        # Check both implementations against the Gaussian marginal likelihood.
        L <- chol(v * (diag(length(y)) + K))
        z <- backsolve(L, y, transpose=TRUE)
        loss <- sum(log(diag(L))) + (length(y)*log(2*pi) + sum(z^2))/2
        ref <- drop(crossprod(X, v * backsolve(L, z))) / rep(pen, times=sizes)
        stopifnot(abs(loss - score) <= 1e-6 * max(1, abs(loss)),
                  max(abs(beta - ref)) <= 1e-6 * max(1, abs(ref)))
    }
    ridge <- function(method) {
        t <- clock()
        if (method == "mgcv") {
            # Penalize the coefficients directly when the group kernels sum to
            # a singular or nearly singular matrix.
            names(blocks) <- paste0("X", seq_len(k))
            form <- reformulate(names(blocks), response="y", intercept=FALSE)
            penalties <- lapply(blocks, function(B) list(diag(ncol(B)), rank=ncol(B)))
            blocks$y <- y
            m <- mgcv::gam(form, data=blocks, method="ML", paraPen=penalties,
                           in.out=list(sp=initial, scale=1))
            beta <- unname(coef(m))
            elapsed <- init_time + clock() - t
            pen <- unname(m$sp)
            stopifnot(m$converged, length(pen) == k, all(is.finite(pen)), all(pen > 0))
            check_ml(SigmaFromBlocks(XX, pen), pen, m$reml.scale, m$gcv.ubre, beta)
            return(record(method, elapsed, beta, code=m$outer.info$conv))
        }
        if (method == "multiridge_cv") {
            opt <- optLambdasWrap(penaltiesinit=initial, XXblocks=XX, Y=y, folds=folds,
                intercept=FALSE, model="linear", score="mse", traceCV=FALSE)
        } else {
            opt <- optLambdas_mgcvWrap(penaltiesinit=initial, XXblocks=XX, Y=y,
                model="linear", tracescore=FALSE)
        }
        pen <- opt$optpen
        stopifnot(!inherits(opt$res$res0, "try-error"), length(pen) == k,
                  all(is.finite(pen)), all(pen > 0), is.finite(opt$res$res1$value))
        K <- SigmaFromBlocks(XX, pen)
        m <- IWLSridge(K, Y=y, model="linear", intercept=FALSE)
        # predictIWLS at the identity recovers coefficients in the original coordinates.
        beta <- drop(predictIWLS(m, Sigmanew=t(X)/rep(pen, times=sizes)))
        elapsed <- init_time + clock() - t
        stopifnot(max(abs(X %*% beta - m$Ypred)) < 1e-6 * max(abs(y)))
        if (method == "multiridge_mgcv")
            check_ml(K, pen, tail(opt$sigmas, 1), opt$res$res1$value, beta)
        record(method, elapsed, beta, code=opt$res$res1$convergence)
    }
    ridge("multiridge_cv")
    ml <- if (ncol(X) <= nrow(X)) "mgcv" else "multiridge_mgcv"
    # With full row rank on the regular observations, the density diverges
    # as the noise variance tends to zero on the appended rows.
    if (save && zeros > 0 && n - zeros <= p) {
        record(ml, "", NULL, code="unbounded")
    } else tryCatch(ridge(ml), error=function(e) {
        message(ml, " failed: ", conditionMessage(e))
        record(ml, "", NULL, code="failed")
    })

    t <- clock()
    lasso <- cv.grpnet(X, glm.gaussian(y), groups=starts, foldid=foldid,
        penalty=sqrt(sizes), intercept=FALSE, standardize=FALSE, n_threads=1)
    beta <- as.numeric(as.matrix(coef(lasso, lambda="lambda.min")$betas))
    record("group_lasso", clock()-t, beta, lasso$lambda.min)
}

warm_p <- if (p <= n) 20L else 80L
fit(X[1:40, seq_len(warm_p)], y[1:40], rep(warm_p %/% 2L, 2), rep(1:5, 8))
invisible(gc())
set.seed(seed)
fit(X, y, sizes, foldid, save=TRUE)
