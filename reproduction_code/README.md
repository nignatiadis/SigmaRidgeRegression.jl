# Reproduction code

## Using the current checkout

The manifest in this directory pins an older revision of SigmaRidgeRegression.
To use the current code for the oracle plots, run the following from the
package root. Each script activates its own directory, so we copy the script
and project to a temporary directory and leave the archived manifest in place.

```sh
work=$(mktemp -d)
cp reproduction_code/Project.toml reproduction_code/oracle_risks.jl "$work/"
julia +release --project="$work" -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
```

To regenerate the plots, run the following after setting up R as described
below. This runs all the simulations and writes the output under `$work`.

```sh
(cd "$work" && mkdir -p identity_covariance exponential_covariance && julia +release oracle_risks.jl)
```

## Archived environment

Requirements:
* `Julia` language  (code has been tested on Julia version 1.6-rc1, but Julia 1.5 should also work) 
* `R` language with the [seagull](https://cran.r-project.org/web/packages/seagull/index.html) package. It can be installed from within `R`, for example using `install.packages("seagull")`. The `R` installation should be detectable from `Julia` using the [RCall.jl](https://juliainterop.github.io/RCall.jl/dev/) package.
* Once the above steps have been completed, the rest of the required Julia packages may be installed as follows: Start the `Julia` REPL in this folder and type `]` to activate the package manager. Then type and enter

```julia
activate .
```
followed by
```julia
instantiate
```
This will automatically install all required Julia dependencies. 



## File description

* `motivation.jl`: Code to reproduce Figures 1 and 2.
* `oracle_risks.jl`: Code to reproduces Figures 4 and S1.
* `cll.jl`: Code to reproduce Tables 1 and 2.
* `million_songs.jl`: Code to reproduce Figures 5 and 6.
* `simulations.jl` and `simulations_plots.jl`: Code to reproduce Figure 7 of the manuscript. Note that you call `simulations.jl` for example via `julia simulations.jl 1` (and similarly up to `6`) and this generates files in `simulation_results`. These results are then loaded by `simulations_plots.jl`.

## Datasets 

There are two datasets that are used in this paper.

* **CLL**: The first dataset (CLL) is already available from within the `SigmaRidgeRegression.jl` package and can be loaded via `CLLData.load()`, also see the 
`dataset/cll_data_preprocessing.jl` file in this repo for details on how this dataset was imported from `R`.
* **Million Songs Dataset**: This file is 200 MB, so it needs to be manually downloaded from the [UCI repository](https://archive.ics.uci.edu/ml/datasets/YearPredictionMSD). In particular, navigate 
to `Data Folder` at that link, download `YearPredictionMSD.txt.zip` and extract the contents of the zip in the `dataset` folder herein.


