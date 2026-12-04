#!/usr/bin/env bash
# Install DialogueSidon2 and RTSS in a dedicated Conda environment.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if (( $# > 1 )) || [[ ${1:-} == --help ]]; then
    echo 'Usage: bash scripts/baselines/dialoguesidon2_setup.sh [install_dir]'
    if (( $# > 1 )); then exit 2; fi
    exit 0
fi

mkdir -p -- "${1:-output/baselines/dialoguesidon2}"
install_dir=$(cd -- "${1:-output/baselines/dialoguesidon2}" && pwd)
env_dir="$install_dir/env"
checkout="$install_dir/Sidon"
revision=b0c5d0ceed571aff3df1583172ab4d357fe9b6de

if [[ ! -d "$checkout" ]]; then
    git clone https://github.com/sarulab-speech/Sidon.git "$checkout"
fi
git -C "$checkout" checkout --detach "$revision"

if [[ ! -d "$env_dir/conda-meta" ]]; then
    conda create --yes --prefix "$env_dir" --override-channels -c conda-forge python=3.12 pip 'ffmpeg>=6,<8'
fi
run=(conda run --no-capture-output --prefix "$env_dir" python)
checkout_url=$("${run[@]}" -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).as_uri())' "$checkout")

# Keep the CUDA wheel pair and the Transformers API used by Sidon's relative-key attention.
"${run[@]}" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch>=2.8,<2.9' 'torchaudio>=2.8,<2.9'
"${run[@]}" -m pip install -e . "sidon @ git+$checkout_url@$revision" \
    'transformers>=4.56.1,<5' 'torchcodec>=0.7,<0.8' 'onnxruntime>=1.20.1'
"${run[@]}" -m pip check

printf 'Run inference from the RTSS root after selecting a GPU with CUDA_VISIBLE_DEVICES.\n'
printf '%q ' "${run[@]}" scripts/baselines/dialoguesidon2.py
printf '%s\n' '--input_dir /path/to/inputs'
