# Speech separation baselines

Run FastDialogueSidon, DialogueSidon2, Kezek, and both WeSep Real-TSE
checkpoints on the same recordings as RTSS. The baselines write their
separations beside the input audio so `rtss.eval` can score them together.

## Before you start

Run the commands from the repository root. Install Conda and Git, and use an
NVIDIA GPU with bfloat16 support for Kezek and a driver compatible with the
CUDA builds listed below. Check GPU availability with `nvidia-smi` and set
`CUDA_VISIBLE_DEVICES` to the device you want to use. Each setup script
installs RTSS and its baseline in a dedicated Python 3.12 environment under
`output/baselines/<baseline>/env`. Setup and first-time model downloads
require network access.

Keep each mono mixture beside its enrollment audio. For evaluation, also
provide an aligned stereo reference with the target on the left and the
residual on the right. Use the mixture's extension for both companion files.

```text
eval_inputs/
└── CallFriend_eng_n/
    ├── clip.wav
    ├── clip_enrollment.wav
    └── clip_reference.wav
```

## Run all baselines on English CallFriend

The batch script sets up and runs each baseline in sequence, including both
WeSep checkpoints. It selects mixture paths containing `CallFriend_eng` and
passes seed 42 to FastDialogueSidon and both WeSep runs.

```bash
bash eval_baselines.sh
```

The default input directory is
`output/eval/dataset_magicodec_131k_60s_dev_metadata`. To use another input
tree, pass its absolute path or a path relative to the repository root.

```bash
bash eval_baselines.sh eval_inputs
```

## Run an individual baseline

Run the setup command, then activate the environment it creates before
running the Python command. Each setup script also accepts an optional
installation directory in place of the default. The examples use
`--input_filter CallFriend_eng`. Omit the flag to select all mixtures or
provide one or more case-insensitive path substrings to select a subset.
Use `--model_path` to select a model. WeSep requires this option, and the
other runners use their official model by default.

| Baseline | CUDA build | Output | Maximum mixture length |
| --- | --- | --- | --- |
| [FastDialogueSidon](#fastdialoguesidon) | 13.0 | Stereo, 24 kHz | 120 seconds |
| [DialogueSidon2](#dialoguesidon2) | 12.8 | Stereo, 24 kHz | Handles long recordings in windows |
| [Kezek](#kezek) | 12.8 | Stereo, 16 kHz | Handles long recordings in windows |
| [WeSep Real-TSE](#wesep-real-tse) | 12.8 | Mono, 16 kHz | 60 seconds |

### FastDialogueSidon

```bash
bash scripts/baselines/fastdialoguesidon_setup.sh
```

```bash
python scripts/baselines/fastdialoguesidon.py \
    --input_dir eval_inputs --input_filter CallFriend_eng --seed 42
```

The runner downloads `higurashi-ai/FastDialogueSidon` on first use.
`--model_path` accepts a different Hugging Face model ID or a local bundle
directory.

### DialogueSidon2

```bash
bash scripts/baselines/dialoguesidon2_setup.sh
```

```bash
python scripts/baselines/dialoguesidon2.py \
    --input_dir eval_inputs --input_filter CallFriend_eng
```

The runner downloads `sarulab-speech/DialogueSidon2` on first use.
`--model_path` accepts a different Hugging Face model ID or a local release
directory containing `config.json` and `model.safetensors`.

### Kezek

```bash
bash scripts/baselines/kezek_setup.sh
```

```bash
python scripts/baselines/kezek.py \
    --input_dir eval_inputs --input_filter CallFriend_eng
```

The runner downloads `manifestro/kezek-v1` on first use.
`--model_path` accepts a different Hugging Face model ID or a local directory
containing `stage1_pairnet.pt`, `fingerprint.pt`, and `separator.pt`.

### WeSep Real-TSE

Set `--model_path` to `tfmap_context_100` for the non-causal model or
`tfmap_context_causal_100` for the causal model. On first use, the Python
runner downloads and verifies the official archive from Google Drive
(about 1 GB), then caches both checkpoints under
`${XDG_CACHE_HOME:-$HOME/.cache}/rtss/baselines/wesep_real_tse/`.
You can also pass a local directory containing `avg_model.pt` and `config.yaml`.
[Official checkpoint source](https://github.com/REAL-TSE/wesep-real-tse#2-download-pretrained-model)

The setup may need a C compiler to build WeSpeaker's `hdbscan` dependency.

```bash
bash scripts/baselines/wesep_real_tse_setup.sh
```

```bash
for model_path in tfmap_context_100 tfmap_context_causal_100; do
    python scripts/baselines/wesep_real_tse.py \
        --input_dir eval_inputs --input_filter CallFriend_eng \
        --model_path "$model_path" --seed 42
done
```

## Output files and evaluation

Each runner writes `<stem>_separated_<hash>.wav` beside the mixture and
`args_<hash>.json` at the input root. The hash identifies the inference
configuration, including the model and seed where applicable.

For stereo baselines, WeSpeaker compares each separated channel with the
enrollment. The runner places the channel with the higher cosine score on
the left. The adjacent `<stem>_separated_<hash>_enroll_matching.json` records
both scores in native channel order and whether the channels were swapped.
The stereo baselines share the evaluation model cache.
[WeSpeaker cache](../../README.md#model-cache-and-selection)

Runners reuse existing separations with the same hash. Stereo runs require
the matching log as well as the WAV. Use `--overwrite` on an individual
runner to regenerate its outputs under the same hash.

With the evaluation environment active, point `rtss.eval` at the same input
tree. Each inference hash gets its own reports, including any existing RTSS
separation. The evaluator scores WeSep's mono output as target-only.
[Evaluation setup and reports](../../README.md#evaluation-cli)

```bash
rtss.eval --input_dir eval_inputs --input_filter CallFriend_eng --metrics core
```
