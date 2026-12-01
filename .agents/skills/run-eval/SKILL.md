---
name: run-eval
description: Run inference and evaluation using a specified mono mixture, enrollment, and stereo reference.
---

# Run inference and evaluation

Use `AGENTS.md` for the project environment.

## Run inference with the CLI

```bash
# Example: separate all mixture + enrollment pairs in `output/eval/dataset_magicodec_131k_60s_dev_metadata`
# Use checkpoint Qwen3-1.7B-magicodec-no-bpe-131k-test/Qwen3-1.7B-magicodec-no-bpe-131k-test-F16.gguf, 
# a 0.8 second lookahead, and a fixed seed of 42:
rtss.separate \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --llm_model_path=Qwen3-1.7B-magicodec-no-bpe-131k-test/Qwen3-1.7B-magicodec-no-bpe-131k-test-F16.gguf \
    --delay_secs=0.8 \
    --seed=42 \
    --overwrite
```
Use --overwrite if you need to overwrite existing separated outputs, e.g. if testing new changes that will affect separation results for the same input files and arguments.
See `src/realtime_speech_separation/inference_cli.py` for all available command-line options and their descriptions.

This will recurse through all subdirectories of --input_dir and process all mixture + enrollment pairs found within.
Example input file structure:
```
input_dir/
├── dataset_a/
│   ├── 1.wav
│   ├── 1_enrollment.wav
│   ├── 1_reference.wav
│   ├── 2.wav
│   ├── 2_enrollment.wav
│   ├── 2_reference.wav
│   └── ...
├── dataset_b/
│   ├── 1.wav
│   ├── 1_enrollment.wav
│   ├── 1_reference.wav
│   ├── 2.wav
│   ├── 2_enrollment.wav
│   ├── 2_reference.wav
│   └── ...
└── ...
```
For each mixture file, the separated output will be generated in-place. For example: [`1.wav`, `1_enrollment.wav`] → `1_separated_dcaf4f46.wav`.
The hash uniquely identifies the inference arguments used for separation so results can be reproduced consistently.
A JSON file containing the inference arguments will be saved at `input_dir/args_<hash>.json`, where the hash matches the one used in the separated output filenames.

The reference files are not used by `rtss.separate` during inference; they are only for evaluation.

## Run evaluation with the CLI

Evaluation needs aligned mixture/reference/separated triples; it does not load
enrollment audio, dataset metadata, dataset VAD, or separator resources.

```bash
rtss.eval \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --metrics core \
    --overwrite
```

`--metrics all` (the default) runs the full protocol after the native backends and
model assets are provisioned. Use `core` for utterance and overlap SI-SDRi,
activity, STOI, and STOIi, or select individual metrics with
`--metrics si_sdri activity stoi`. Subsets are marked as partial evaluations.
Consult the README for backend setup, offline use, and CPU thread controls.
[Evaluation CLI](../../../README.md#evaluation-cli) ·
[CPU cost and parallelism](../../../README.md#cpu-cost-and-parallelism)

Evaluation defaults to CPU. For CUDA evaluation, run `nvidia-smi` and choose
the least busy GPU following the repository's GPU etiquette. Set
`CUDA_VISIBLE_DEVICES` to that GPU's index or UUID. `--gpu` uses the first
visible device as `cuda:0`. This example assumes GPU 1 is available.

```bash
CUDA_VISIBLE_DEVICES=1 rtss.eval --input_dir=eval_inputs --metrics core --gpu
```

The full protocol includes TER, which requires a CUDA build of pywhispercpp
when using `--gpu`. Follow the managed CUDA setup for the full evaluation.
[GPU etiquette](../../../AGENTS.md#gpu-etiquette) ·
[Managed NVIDIA GPU install](../../../README.md#nvidia-gpu)

Use `--input_filter` to constrain processing and reports, including reused results.
For development smoke tests, first copy triples to a temporary directory, then
use `--input_filter` and `--overwrite` there. CPU and CUDA results have separate
evaluation IDs. CUDA IDs use the logical device and backend settings, so a
different physical GPU can reuse a compatible result with the same evaluation
configuration. Use `--overwrite` to score again on the selected GPU under the
current evaluation ID. Reuse requires matching source hashes and evaluation
configuration, structural compatibility, and no VAD, metric, speaker, or ASR
backend failure.
Undefined scores and ineligible intervals remain reusable. Summaries are rebuilt
for the current selection. An empty selection succeeds before model preflight.
Nonzero exit status indicates invalid triples, configuration errors, file I/O
errors, or requested backend failures.

## Interpret the results

For inference hash `dcaf4f46`, evaluation identity `<evaluation_id>`, and an
unfiltered selection, the output includes:

```text
input_dir/
├── dataset_a/
│   ├── 1.wav
│   ├── 1_reference.wav
│   ├── 1_separated_dcaf4f46.wav
│   └── 1_results_dcaf4f46_<evaluation_id>.json
├── dataset_b/
│   ├── 2.wav
│   ├── 2_reference.wav
│   ├── 2_separated_dcaf4f46.wav
│   └── 2_results_dcaf4f46_<evaluation_id>.json
├── args_dcaf4f46.json
├── metrics_dcaf4f46_<evaluation_id>_all.csv
└── summary_dcaf4f46_<evaluation_id>_all.json
```

Inference writes `args_<inference_hash>.json`. Evaluation results retain that hash
and add an evaluation ID covering package version, selected metrics, settings,
VAD/metric/speaker/ASR backend versions, and model digests. Source audio hashes
are separate reuse keys. Run an unfiltered evaluation for the full-set report,
then rerun with the same metric settings and one `--input_filter` per dataset.
Filtered reports replace `all` with a selection digest and coexist with full-set
reports. The summary records filter terms and selected mixture paths.

Per-separation JSON contains source/configuration provenance, T/R availability,
raw VAD intervals and utterances, separate reference/separated VAD errors,
interval scores with statuses/reasons and paired improvement components,
activity/edit counts, and missing-output diagnostics. Mono output is target-only;
residual measurements are explicitly unavailable. Disabled metrics are explicit.

Summary JSON pools interval scores and sums raw activity and edit counts. It
includes distributions, metric and recording coverage, exclusions by reason, and
processed/invalid/reused/failed recording counts. TER is pooled by language and
then weighted by reference activity within each channel. The CSV has one row per
separation with channel statuses, scalar summaries, raw counts, and coverage.
Use the summary JSON for corpus scores.

Metric definitions and aggregation rules live in the
[evaluation protocol](../../../docs/evaluation-protocol.md).
