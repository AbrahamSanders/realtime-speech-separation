#!/usr/bin/env bash
# Set up and run the separation baselines on the English CallFriend subset.
set -euo pipefail

if (( $# > 1 )) || [[ ${1:-} == --help ]]; then
    echo 'Usage: bash eval_baselines.sh [input_dir]'
    if (( $# > 1 )); then exit 2; fi
    exit 0
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
input_dir=${1:-output/eval/dataset_magicodec_131k_60s_dev_metadata}
if [[ ! -d "$input_dir" ]]; then
    printf 'Input directory does not exist: %s\n' "$input_dir" >&2
    exit 1
fi

run_inference() {
    local baseline=$1
    shift
    conda run --no-capture-output --prefix "output/baselines/$baseline/env" \
        python "scripts/baselines/$baseline.py" \
        --input_dir "$input_dir" --input_filter CallFriend_eng "$@"
}

bash scripts/baselines/fastdialoguesidon_setup.sh
run_inference fastdialoguesidon --seed 42

bash scripts/baselines/dialoguesidon2_setup.sh
run_inference dialoguesidon2

bash scripts/baselines/kezek_setup.sh
run_inference kezek

bash scripts/baselines/wesep_real_tse_setup.sh
for model_path in tfmap_context_100 tfmap_context_causal_100; do
    run_inference wesep_real_tse --model_path "$model_path" --seed 42
done
