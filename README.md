# Realtime Speech Separation (RTSS)

A real-time streaming Target Speaker Extraction (TSE) system based on an autoregressive codec LM.

The system performs an enrollment-conditioned speech separation task, converting mono-channel speech mixtures
into stereo audio with the target (T) speaker isolated on the left channel. All other residual (R) speakers
end up on the right channel:

```text
# Two-speaker Mixture:
Enroll(S1): Mono (S1+S2) -> Stereo (S1, S2)
Enroll(S2): Mono (S1+S2) -> Stereo (S2, S1)

# Three-speaker Mixture:
Enroll(S1): Mono (S1+S2+S3) -> Stereo (S1, S2+S3)
Enroll(S2): Mono (S1+S2+S3) -> Stereo (S2, S1+S3)
Enroll(S3): Mono (S1+S2+S3) -> Stereo (S3, S1+S2)

# N-speaker Mixture:
Enroll(S1): Mono (S1+...+SN) -> Stereo (S1, S2+...+SN)
Enroll(S2): Mono (S1+...+SN) -> Stereo (S2, S1+S3+...+SN)
...
Enroll(SN): Mono (S1+...+SN) -> Stereo (SN, S1+...+S(N-1))
```

## Installation

The package supports Python 3.11+. In your preferred Python environment, install
the package as follows, optionally including development dependencies:

```bash
# Core audio utilities
python -m pip install -e .

# Development install (used by CI)
python -m pip install -e '.[dev]'
```

Install the extras needed for your workflow:

```bash
python -m pip install -e '.[inference]'  # rtss.separate
python -m pip install -e '.[client]'     # rtss.client (includes inference)
python -m pip install -e '.[eval]'       # rtss.eval with manual dependency setup
python -m pip install -e '.[training]'   # scripts/training
python -m pip install -e '.[data]'       # scripts/data_prep and scripts/eval_prep
```

Inference, training, and codec-based data preparation also require the local
`MagiCodec` clone described in [the architecture](docs/architecture.md).
The base and development installs do not load models or require the optional
runtime stacks. Python support for extras depends on their dependencies.

### Managed install for full evaluation

On Linux x86-64 with glibc 2.39 or newer, you can install the full evaluation
CLI with Conda configured for conda-forge, such as Miniforge. The environment
includes Python 3.12, the `eval` extra, the compiler and headers for PESQ,
and the ViSQOL wheel. Run these commands from the repository root.

```bash
conda env create --file environment.eval.yml
conda activate rtss-eval
```

With the environment active, run `rtss.eval --input_dir <dir>` to evaluate
your audio. The first full run needs network access to download missing model
files and writable caches to store them. Later runs can use the cached models
offline.

## Usage

### Inference CLI

```bash
# Example: separate all mixture + enrollment pairs in `output/eval/dataset_magicodec_131k_60s_dev_metadata`
# Use checkpoint Qwen3-1.7B-magicodec-no-bpe-131k-test/Qwen3-1.7B-magicodec-no-bpe-131k-test-F16.gguf, 
# a 0.8 second lookahead, and a fixed seed of 42:
rtss.separate \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --llm_model_path=Qwen3-1.7B-magicodec-no-bpe-131k-test/Qwen3-1.7B-magicodec-no-bpe-131k-test-F16.gguf \
    --delay_secs=0.8 \
    --seed=42
```

### Evaluation CLI

After inference is complete, you can run evaluation using the CLI:

```bash
# Example: evaluate all mixture + separation + reference triples in `output/eval/dataset_magicodec_131k_60s_dev_metadata`
rtss.eval \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --metrics core
```

`core` runs utterance and overlap SI-SDRi, speech activity, STOI, and STOI
improvement. Select individual metrics with `--metrics si_sdri activity stoi`,
or extend the core set with `--metrics core pesq`. The default `--metrics all`
runs the full protocol. The managed install includes the required speequal
wheel. Metric subsets are marked as partial evaluations.
[Managed install](#managed-install-for-full-evaluation) ·
[Evaluation protocol](docs/evaluation-protocol.md)

Evaluation uses the supplied mixture, reference, and separated audio and packaged
Silero VAD on CPU. Enrollment and dataset metadata are unnecessary. Channels keep
their target/residual assignment; target-only output is supported. Evaluation
resamples the audio to 16 kHz. The three files must already be aligned and
must have equal lengths of at least one second after resampling.

#### Reports and dataset selections

| Output | Location and filename | Contents |
| --- | --- | --- |
| Separation result | Beside the mixture, `<file_id>_results_<inference_hash>_<evaluation_id>.json` | Source fingerprints, fixed T/R availability, VAD bounds, interval scores and reasons, activity and edit counts, transcripts, and speaker prototype coverage |
| Summary | In `input_dir`, `summary_<inference_hash>_<evaluation_id>_<selection_id>.json` | Pooled intervals and raw counts, per-channel recording and metric coverage, exclusions, and selection provenance |
| Recording CSV | In `input_dir`, `metrics_<inference_hash>_<evaluation_id>_<selection_id>.csv` | One row per separation with T/R statuses, means, counts, and coverage. Blank scores indicate an unavailable value. |

The evaluation ID covers the package version, resolved metrics and settings,
backend versions, and model digests. The selection ID is `all` for an unfiltered
run or a digest of the case-insensitive filter terms. Run on the full set first,
then use the same settings with `--input_filter CallFriend_eng_s` or
`--input_filter amicorpus_one_vs_all` for separate dataset reports. Each report
includes only separations reached by its selection, and the files coexist.
Multiple filter terms match if any term occurs in the mixture path.

Reuse requires compatible results with matching input fingerprints and settings
and no VAD, metric, speaker, or ASR failure. Nonempty runs check backend and
model versions even when every result is cached. Summaries are rebuilt from
the selected results on each run. Invalid triples and backend failures yield a
nonzero exit status. Known inference hashes still receive reports for all-invalid
audio or empty metric populations. An empty selection returns success before
model preflight and report writing. Undefined scores and ineligible
intervals carry explicit reasons. Use the pooled summary for corpus scores.
[Coverage and aggregation rules](docs/evaluation-protocol.md#reporting)

#### CPU cost and parallelism

Evaluation processes mixtures sequentially on CPU. Full runs add native
utterance scoring, ONNX quality and speaker models, and full-channel Whisper
transcription. Whisper alone needs a 1.62 GB model on disk plus inference memory
and transcribes each available reference/output channel pair. Use `core` or an
individual metric to keep development runs small. After installing the runtimes
and provisioning the assets below, evaluation can run offline.

Set OpenMP and MKL thread limits before launching the CLI.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 rtss.eval --input_dir eval_inputs --metrics core
```

RTSS leaves thread counts to the backends. Silero VAD 6.2.1 calls `torch.set_num_threads(1)` on import
and sets the process-wide PyTorch intra-op count to one even with those variables
set. DNSMOS and WeSpeaker use ONNX Runtime session defaults. Whisper uses its
own thread defaults, up to four threads in pywhispercpp 1.5.1. For parallel jobs,
use scheduler or container CPU allocations and give each process a disjoint
mixture selection.
[PyTorch thread variables](https://docs.pytorch.org/docs/stable/threading_environment_variables.html) ·
[Silero VAD 6.2.1](https://github.com/snakers4/silero-vad/blob/v6.2.1/src/silero_vad/model.py) ·
[ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) ·
[pywhispercpp 1.5.1](https://github.com/absadiki/pywhispercpp/blob/v1.5.1/pywhispercpp/model.py)

#### PESQ setup

The `eval` extra includes the native `pesq` wrapper. Building PESQ from PyPI
requires a C compiler and Python development headers. Pip's
isolated build installs Cython and NumPy for the extension. For tested Python
and NumPy versions, see the
[Stage 5 implementation notes](docs/plans/eval_cli.md#stage-5--add-pesq).

Select PESQ with `--metrics pesq` or add it to the core metrics with
`--metrics core pesq`.

#### ViSQOL setup

Select ViSQOL with `--metrics visqol` or add it to a subset with
`--metrics core visqol`. Evaluation loads the speech lattice model bundled with
speequal's native binding and scores offline. ViSQOL requires at least three
seconds of detected speech per reference utterance. It takes up to the first
nine seconds of the span and adds half a second of silence to each end of both
signals.

For a plain pip install, install the wheel alongside the `eval` extra. The
wheel was tested on Linux x86-64 with CPython 3.12 and glibc 2.39.

```bash
python -m pip install --only-binary=speequal 'speequal>=3.3.3.post1'
```

The source revision, model checksum, and native comparison are in the
[ViSQOL implementation notes](docs/plans/eval_zero_config.md#stage-2--use-speequal-for-visqol).

#### DNSMOS-P.808 setup

Select DNSMOS-P.808 with `--metrics dnsmos_p808` or add it to the core metrics
with `--metrics core dnsmos_p808`. The `eval` extra includes the CPU runtime.
Evaluation scores separated utterances with at least three seconds of detected
speech using two local ONNX models.

Evaluation verifies both ONNX files in `~/.torchmetrics/DNSMOS/DNSMOS/` before
scoring and downloads any missing or invalid file from the pinned Microsoft
revision. Downloads require network access and a writable cache. Runs with both
verified files cached can score DNSMOS offline.
[DNSMOS provisioning notes](docs/plans/eval_zero_config.md#stage-1--provision-dnsmos-models-during-preflight)

#### WeSpeaker setup

Install the `eval` extra to use the multilingual VoxBlink2 SimAMResNet34 ONNX
export. The extra includes CPU ONNX Runtime and the TorchAudio frontend. When
choosing PyTorch and TorchAudio builds manually, use compatible builds for the
same CPU or CUDA variant. Evaluation runs on CPU.
[TorchAudio compatibility](https://docs.pytorch.org/audio/main/installation.html)

```bash
rtss.eval \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --metrics core speaker_cosine
```

The first run downloads and verifies the export from ModelScope. A valid cache
entry under `${XDG_CACHE_HOME:-$HOME/.cache}/rtss/wespeaker/` serves later runs
offline. You can also supply `--speaker_model_path` to use a local copy. Reference
and separated utterances each need three seconds of detected speech to produce
an embedding. The score is raw cosine similarity in `[-1, 1]`. See the
[Stage 8 implementation notes](docs/plans/eval_cli.md#stage-8--add-wespeaker-similarity)
for model provenance and validation.

#### Whisper setup

Select `--metrics ter` to measure agreement between the Whisper transcripts
of the reference and separated audio. The `eval` extra includes pywhispercpp and
JiWER. TER runs on CPU and defaults to Whisper `large-v3-turbo` (about 1.62 GB).
Pywhispercpp downloads the chosen model on a cache miss and reuses it offline.
The recording and summary JSONs include the model's SHA-256, which also goes
into the evaluation ID.

```bash
rtss.eval \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --metrics ter
```

Use `--asr_model_name base.en` to choose another named pywhispercpp model.
English-only models such as `base.en` use English automatically. Multilingual
models detect the language from each reference channel and use it for the
paired separated channel. Use `--asr_language en` to select English explicitly.
TER uses word tokens for languages such as English and character tokens for
languages such as Mandarin and Japanese. Summaries report language-specific and
overall TER separately for T and R. Overall TER weights each language by its raw reference
VAD activity. [TER protocol](docs/evaluation-protocol.md#token-error-rate) ·
[Whisper implementation notes](docs/plans/eval_zero_config.md#stage-4--use-the-named-whisper-model-and-report-its-actual-digest)

### Usage Notes

Use `--overwrite` with either `rtss.separate` or `rtss.eval` to force reprocessing.

You can also use the `--input_filter` flag to specify a subset of input files to process. 
This can be useful when you only want to re-run inference or evaluation on specific files.
This filter matches any part of the full input file path. For example:
```bash
rtss.separate \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --input_filter "CallFriend_deu/5178" \
    --overwrite
```
will re-process only the inputs within `output/eval/dataset_magicodec_131k_60s_dev_metadata/CallFriend_deu/5178`

## Development

Run the checks in this environment:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

Direct runtime dependencies can be found in `pyproject.toml`. 
The `dev` extra installs pytest & Ruff. Tests run offline and generate their audio in
temporary directories. CI runs the same checks on Python 3.11 and 3.14.

[MIT license](LICENSE). The adapted WeSpeaker frontend carries the
[Apache 2.0 license](LICENSE-WeSpeaker).
