#!/usr/bin/env bash
# Create a managed evaluation environment.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
case "${1:-}" in
    cpu)
        conda env create --file environment.eval.yml
        exit 0
        ;;
    gpu)
        conda env create --file environment.eval-gpu.yml
        ;;
    *)
        echo "Usage: bash scripts/setup_eval.sh {cpu|gpu}" >&2
        exit 2
        ;;
esac

# Build the supported release from source before pip resolves the eval extra.
# Resolve bundled and Conda libraries relative to the installed wheel.
DEBUG=0 GGML_CUDA=1 CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}" \
CMAKE_BUILD_WITH_INSTALL_RPATH=ON CMAKE_INSTALL_RPATH='$ORIGIN;$ORIGIN/../..' \
    conda run --no-capture-output -n rtss-eval-gpu python -m pip install \
    --no-binary=pywhispercpp --no-cache-dir --no-deps 'pywhispercpp==1.5.1'

conda run --no-capture-output -n rtss-eval-gpu python -m pip install \
    --only-binary=pesq,speequal -e '.[eval]' 'torch>=2.13' \
    'onnxruntime-gpu[cuda,cudnn]>=1.32' 'speequal>=3.3.3.post1'
