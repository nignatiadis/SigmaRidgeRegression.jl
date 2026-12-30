#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p logs
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12
fi
uv pip install --python .venv/bin/python -r requirements.txt
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
Rscript --vanilla setup.R
