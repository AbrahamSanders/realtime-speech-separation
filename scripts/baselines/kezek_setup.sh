#!/usr/bin/env bash
# Install Kezek and RTSS in a dedicated Conda environment.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if (( $# > 1 )) || [[ ${1:-} == --help ]]; then
    echo 'Usage: bash scripts/baselines/kezek_setup.sh [install_dir]'
    if (( $# > 1 )); then exit 2; fi
    exit 0
fi

mkdir -p -- "${1:-output/baselines/kezek}"
install_dir=$(cd -- "${1:-output/baselines/kezek}" && pwd)
env_dir="$install_dir/env"
revision=e6af6cf4b3b8c97517e22f988df9d3965755186d

if [[ ! -d "$env_dir/conda-meta" ]]; then
    conda create --yes --prefix "$env_dir" --override-channels -c conda-forge python=3.12 pip
fi
run=(conda run --no-capture-output --prefix "$env_dir" python)

# Install CUDA builds first so Kezek and the enrollment matcher share the wheel pair.
"${run[@]}" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch>=2.8' 'torchaudio>=2.8'
"${run[@]}" -m pip install -e . "kezek @ git+https://github.com/Manifestro/kezek.git@$revision" 'onnxruntime>=1.20.1'
"${run[@]}" -m pip check

printf 'Run inference from the RTSS root after selecting a GPU with CUDA_VISIBLE_DEVICES.\n'
printf '%q ' "${run[@]}" scripts/baselines/kezek.py
printf '%s\n' '--input_dir /path/to/inputs'
