#!/usr/bin/env bash
# Install FastDialogueSidon and RTSS in a dedicated Conda environment.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if (( $# > 1 )) || [[ ${1:-} == --help ]]; then
    echo 'Usage: bash scripts/baselines/fastdialoguesidon_setup.sh [install_dir]'
    if (( $# > 1 )); then exit 2; fi
    exit 0
fi

mkdir -p -- "${1:-output/baselines/fastdialoguesidon}"
install_dir=$(cd -- "${1:-output/baselines/fastdialoguesidon}" && pwd)
env_dir="$install_dir/env"
checkout="$install_dir/FastDialogueSidon"

if [[ ! -d "$checkout" ]]; then
    git clone https://github.com/higurashi-ai/FastDialogueSidon.git "$checkout"
fi
git -C "$checkout" checkout --detach da37ddda3485a3c0704dc9333f891aca1ef0ba52

if [[ ! -d "$env_dir/conda-meta" ]]; then
    conda create --yes --prefix "$env_dir" --override-channels -c conda-forge python=3.12 pip 'ffmpeg>=6,<8'
fi
run=(conda run --no-capture-output --prefix "$env_dir" python)
"${run[@]}" -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0 torchaudio==2.11.0
"${run[@]}" -m pip install -e "$checkout/triton" -e . 'onnxruntime>=1.20.1' 'huggingface-hub>=0.34' 'torchcodec==0.11.0'
"${run[@]}" -m pip check

printf 'Run inference from the RTSS root after selecting a GPU with CUDA_VISIBLE_DEVICES.\n'
printf '%q ' "${run[@]}" scripts/baselines/fastdialoguesidon.py
printf '%s\n' '--input_dir /path/to/inputs'
