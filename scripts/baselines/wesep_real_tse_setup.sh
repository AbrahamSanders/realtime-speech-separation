#!/usr/bin/env bash
# Install the WeSep Real-TSE inference runtime and RTSS in a dedicated Conda environment.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if (( $# > 1 )) || [[ ${1:-} == --help ]]; then
    echo 'Usage: bash scripts/baselines/wesep_real_tse_setup.sh [install_dir]'
    if (( $# > 1 )); then exit 2; fi
    exit 0
fi

mkdir -p -- "${1:-output/baselines/wesep_real_tse}"
install_dir=$(cd -- "${1:-output/baselines/wesep_real_tse}" && pwd)
env_dir="$install_dir/env"
upstream_dir="$install_dir/upstream"
revision=d9ed77d788e9bc8ca08d15854defe404e4593773
wespeaker_revision=8f53b6485d9f88a207bd17e7f8dba899495ec794

if [[ ! -d "$upstream_dir/.git" ]]; then
    git clone --no-checkout https://github.com/REAL-TSE/wesep-real-tse.git "$upstream_dir"
fi
git -C "$upstream_dir" checkout --detach "$revision"
if [[ ! -d "$env_dir/conda-meta" ]]; then
    conda create --yes --prefix "$env_dir" --override-channels -c conda-forge python=3.12 pip setuptools
fi
run=(conda run --no-capture-output --prefix "$env_dir" python)

# Keep TorchAudio's native load backend, which switches to TorchCodec in 2.9.
"${run[@]}" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    'torch>=2.7.1,<2.9' 'torchaudio>=2.7.1,<2.9'
# Install the packages used by evaluate.py without the training and development requirement pins.
# WeSpeaker imports its diarization and frontend dependencies at startup.
"${run[@]}" -m pip install -e . "$upstream_dir" \
    "wespeaker @ git+https://github.com/wenet-e2e/wespeaker.git@$wespeaker_revision" \
    'PyYAML>=6' 'onnxruntime>=1.20.1' 's3prl>=0.4.18' 'openai-whisper>=20240930' 'peft>=0.15.2'
"${run[@]}" -m pip check
"${run[@]}" "$upstream_dir/evaluate.py" --help

printf 'Extract the official checkpoints into %s.\n' "$install_dir/pretrained"
printf 'See https://github.com/REAL-TSE/wesep-real-tse#2-download-pretrained-model for the archive.\n'
printf 'Run inference from the RTSS root after selecting a GPU with CUDA_VISIBLE_DEVICES.\n'
printf '%q ' "${run[@]}" scripts/baselines/wesep_real_tse.py --upstream_dir "$upstream_dir"
printf '%s\n' '--input_dir /path/to/inputs --checkpoint tfmap_context_100'
