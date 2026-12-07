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
python -m pip install -e '.[eval]'       # rtss.eval in a self-managed environment
python -m pip install -e '.[training]'   # scripts/training
python -m pip install -e '.[data]'       # scripts/data_prep and scripts/eval_prep
```

Inference, training, and codec-based data preparation also require the local
`MagiCodec` clone described in [the architecture](docs/architecture.md).
The base and development installs do not load models or require the optional
runtime stacks. Python support for extras depends on their dependencies.

### Managed install for full evaluation

The managed installs use Python 3.12 on Linux x86-64 with glibc 2.39 or newer.
Both include prebuilt PESQ and ViSQOL.

#### CPU

Use the managed CPU setup for full evaluation without a compiler. Once the
environment is ready, run `rtss.eval --input_dir eval_inputs` with your audio
triples. [Managed CPU setup](docs/architecture.md#managed-cpu-setup)

#### NVIDIA GPU

The GPU setup requires a CUDA 13-compatible NVIDIA GPU and host driver.
The setup installs the toolkit and a C++ compiler, builds a CUDA Whisper
wheel, and then installs the evaluation dependencies.
The build targets the visible GPU architecture by default. Set
`CUDA_VISIBLE_DEVICES` before setup and evaluation to select a GPU by index or
UUID. [Managed GPU setup](docs/architecture.md#managed-gpu-setup) ·
[NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

#### First run and model caches

The first full run needs network access to GitHub, ModelScope, and Hugging
Face to download DNSMOS, WeSpeaker, and Whisper models into writable caches.
Allow about 2 GB for the default model caches. The tested CPU environment occupied
about 5 GB, and installation also needs room for temporary package files. Keep
the caches to evaluate new audio or reuse existing results offline.
`--metrics core` works offline with empty download caches because Silero VAD
ships with its package.

### Self-managed evaluation

Install the evaluation extra from the repository root. If you plan to use
CUDA, install compatible CUDA builds of PyTorch and TorchAudio first and
follow the Whisper build steps below for GPU transcription. The extra includes
PESQ. If pip builds PESQ from source, make a C compiler and headers for your
Python version available.

```bash
python -m pip install -e '.[eval]'
```

For ViSQOL, install a speequal binary wheel. The Linux x86-64 wheels for
`3.3.3.post1` cover CPython 3.12 and 3.14 with glibc 2.39 or newer.
[speequal release files](https://pypi.org/project/speequal/3.3.3.post1/#files)

```bash
python -m pip install --only-binary=speequal 'speequal>=3.3.3.post1'
```

For DNSMOS or WeSpeaker, choose one ONNX Runtime distribution. The CUDA wheel
supports CPU evaluation as well.

```bash
# CPU
python -m pip install 'onnxruntime>=1.20.1'

# CUDA 13 (use compatible CUDA builds of PyTorch and TorchAudio)
python -m pip install 'onnxruntime-gpu[cuda,cudnn]>=1.32'
```

To run token error rate (TER) with `--gpu`, build pywhispercpp with CUDA before
installing `.[eval]`. Make the CUDA toolkit and a compatible C++ compiler
available to CMake, and adjust `/usr/local/cuda/lib64` if your toolkit is
installed elsewhere. `--force-reinstall` replaces an existing CPU wheel of the
same version. [CUDA compiler requirements](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/#host-compiler-support-policy)

```bash
DEBUG=0 GGML_CUDA=1 CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    CMAKE_INSTALL_RPATH='$ORIGIN;/usr/local/cuda/lib64' \
    python -m pip install --force-reinstall --no-deps --no-cache-dir \
    --no-binary=pywhispercpp 'pywhispercpp==1.5.1'
python -m pip install -e '.[eval]'
```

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

For comparative inference against baseline separators, see the [baseline setup and usage guide](scripts/baselines/README.md).

### Evaluation CLI

Put the mixture, reference, and each separation together in `--input_dir` or
in the same subdirectory. Here is an example of the filenames `rtss.eval` pairs.

| Example file | Audio |
| --- | --- |
| `clip.wav` | Mono mixture |
| `clip_reference.wav` | Stereo reference with the target on the left and residual speakers on the right |
| `clip_separated_run1.wav` | Separation with the same channel order, or mono for target-only output |

The reference uses the same extension as the mixture. The CLI uses the suffix
after `_separated_` to group reports by inference configuration. `rtss.separate`
generates this suffix automatically. When bringing your own outputs, use a
consistent suffix across recordings for each separator configuration.

```bash
# Example: evaluate all mixture + separation + reference triples in `output/eval/dataset_magicodec_131k_60s_dev_metadata`
rtss.eval \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --metrics core
```

`core` runs utterance and overlap SI-SDRi, speech activity, STOI, and STOI
improvement. Select individual metrics with `--metrics si_sdri activity stoi`,
or extend the core set with `--metrics core pesq`. The default `--metrics all`
runs the full protocol. Metric subsets are marked as partial evaluations.
[Managed install](#managed-install-for-full-evaluation) ·
[Evaluation protocol](docs/evaluation-protocol.md)

Evaluation runs on CPU by default and uses the packaged Silero VAD. Enrollment
and dataset metadata are optional. Evaluation resamples the audio to 16 kHz.
The three files must already be aligned and must have equal lengths of at least
one second after resampling.

Use `--gpu` to run Silero VAD, SI-SDR, DNSMOS, WeSpeaker, and Whisper on
`cuda:0`, the first CUDA device visible to the process. The default metric
selection needs a CUDA build of pywhispercpp for TER. Audio loading and
resampling, interval bookkeeping, DNSMOS and WeSpeaker feature extraction,
speech activity counts, STOI and STOI improvement, PESQ, ViSQOL, TER edit
counts, and reporting run on CPU. Whisper transcripts and TER can differ
between CPU and CUDA.

```bash
CUDA_VISIBLE_DEVICES=0 rtss.eval --input_dir eval_inputs --gpu
```

[Managed NVIDIA GPU install](#nvidia-gpu) · [Self-managed evaluation](#self-managed-evaluation)

#### Reports and dataset selections

| Output | Location and filename | Contents |
| --- | --- | --- |
| Separation result | Beside the mixture, `<file_id>_results_<inference_hash>_<evaluation_id>.json` | Source fingerprints, fixed T/R availability, VAD bounds, interval scores and reasons, activity and edit counts, transcripts, and speaker prototype coverage |
| Summary | In `input_dir`, `summary_<inference_hash>_<evaluation_id>_<selection_id>.json` | Pooled intervals and raw counts, per-channel recording and metric coverage, exclusions, and selection provenance |
| Recording CSV | In `input_dir`, `metrics_<inference_hash>_<evaluation_id>_<selection_id>.csv` | One row per separation with T/R statuses, means, counts, and coverage. Blank scores indicate an unavailable value. |

The evaluation ID covers the package version, resolved metrics and settings,
backend versions, and model digests. CPU and CUDA reports have separate IDs and
coexist. CUDA IDs use logical settings such as `cuda:0` and the active ONNX
provider, so exposing the same GPU by index or UUID gives the same ID for the
same evaluation configuration. `--overwrite` recomputes results for the current
evaluation ID. The selection ID is `all` for an unfiltered run or a digest of
the case-insensitive filter terms. Run on the full set first, then use the same
settings with `--input_filter CallFriend_eng_s` or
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

Evaluation processes mixtures sequentially. Full CPU runs add native
utterance scoring, ONNX quality and speaker models, and full-channel Whisper
transcription for each available reference/output channel pair. Use `core` or an
individual metric to keep development runs small.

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

#### Model cache and selection

DNSMOS verifies and caches its models under `~/.torchmetrics/DNSMOS/DNSMOS/`.
WeSpeaker caches its verified ONNX export under
`${XDG_CACHE_HOME:-$HOME/.cache}/rtss/wespeaker/`. Use `--speaker_model_path` to
select a local WeSpeaker export. [Managed install](#managed-install-for-full-evaluation)

Whisper defaults to `large-v3-turbo` (1.62 GB) and pywhispercpp stores it under
`${XDG_DATA_HOME:-$HOME/.local/share}/pywhispercpp/models/` on Linux. Use
`--asr_model_name base.en` to choose another supported name. English-only models
use English automatically. Multilingual models detect the language from each
reference channel and use it for the paired separated channel. Use
`--asr_language en` to select English explicitly.
[TER protocol](docs/evaluation-protocol.md#token-error-rate)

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
