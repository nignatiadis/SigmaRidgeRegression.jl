options(repos = c(CRAN = "https://cloud.r-project.org"))
dir.create(".Rlibrary", showWarnings = FALSE)
.libPaths(c(".Rlibrary", .libPaths()))

# Keep the versions used in the pilot, even after a new CRAN release.
versions <- c(multiridge = "1.11", adelie = "1.0.10")
for (package in names(versions)) {
    version <- versions[[package]]
    if (length(find.package(package, quiet = TRUE)) && packageVersion(package) == version)
        next
    if (!requireNamespace("remotes", quietly = TRUE))
        install.packages("remotes", lib = .libPaths()[1])
    remotes::install_version(package, version, lib = .libPaths()[1], upgrade = "never")
    stopifnot(packageVersion(package) == version)
}
