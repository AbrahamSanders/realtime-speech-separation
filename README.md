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
python -m pip install -e '.[eval]'       # rtss.eval, including PESQ, WeSpeaker, and Whisper TER
python -m pip install -e '.[training]'   # scripts/training
python -m pip install -e '.[data]'       # scripts/data_prep and scripts/eval_prep
```

Inference, training, and codec-based data preparation also require the local
`MagiCodec` clone described in [the architecture](docs/architecture.md).
The base and development installs do not load models or require the optional
runtime stacks. Python support for extras depends on their dependencies.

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
runs the full protocol and requires the native ViSQOL binding and model assets
described below. Metric subsets are marked as partial evaluations.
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
the official Python binding and works offline after installation. ViSQOL requires
at least three seconds of detected speech per reference utterance. It takes up to
the first nine seconds of the span and adds half a second of silence to each end
of both signals.

Build the binding separately from the `eval` extra. The commands below were
tested on Linux x86-64 with Python 3.12, GCC 13, and Bazel 5.3.2. Install that
Bazel version on `PATH` and run from your evaluation environment. The pinned
binding uses a Protobuf API removed in version 6.

```bash
python -m pip install 'setuptools>=77' 'protobuf>=3.20.3,<6'
git clone https://github.com/google/visqol.git
cd visqol
git checkout 38d0b0163e441047d4429bf07ad09e5b9031d02c

# Update the upstream pybind11 build dependency for Python 3.12.
sed -i \
    -e 's/pybind11-2\.9\.2/pybind11-2.11.2/' \
    -e 's/v2\.9\.2\.tar\.gz/v2.11.2.tar.gz/' \
    -e 's/6bd528c4dbe2276635dc787b6b1f2e5316cf6b49ee3e150264e455a0d68d19c1/c38f52f75a4e2af9a5bcff2368713101585acc06963891af5f03eaa7f4c04242/' \
    WORKSPACE

# Supply the header that the pinned TensorFlow Lite source needs with GCC 13.
printf '%s\n' 'build --per_file_copt=.*tensorflow/lite/kernels/internal/spectrogram[.]cc@-include,cstdint' >> .bazelrc
export PYTHON_BIN_PATH="$(command -v python)"
bazel build -c opt //:similarity_result_py_pb2 //:visqol_config_py_pb2 //python:visqol_lib_py.so
python -m pip install --no-build-isolation .
```

The source revision, model checksum, and native test details are in the
[Stage 6 implementation notes](docs/plans/eval_cli.md#stage-6--add-visqol).

#### DNSMOS-P.808 setup

Select DNSMOS-P.808 with `--metrics dnsmos_p808` or add it to the core metrics
with `--metrics core dnsmos_p808`. The `eval` extra includes the CPU runtime.
Evaluation scores separated utterances with at least three seconds of detected
speech using two local ONNX models.

Run this setup once with network access. For offline deployment, copy the two
verified files to `~/.torchmetrics/DNSMOS/DNSMOS/` for the account running
evaluation.

```bash
(
    set -eu
    dnsmos_staging=$(mktemp -d)
    trap 'rm -r -- "$dnsmos_staging"' EXIT
    cd "$dnsmos_staging"
    dnsmos_source=https://raw.githubusercontent.com/microsoft/DNS-Challenge/785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/DNSMOS
    curl --fail --location --output model_v8.onnx "$dnsmos_source/model_v8.onnx"
    curl --fail --location --output sig_bak_ovr.onnx "$dnsmos_source/sig_bak_ovr.onnx"
    sha256sum --check <<'EOF'
9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91  model_v8.onnx
269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd  sig_bak_ovr.onnx
EOF
    dnsmos_cache=~/.torchmetrics/DNSMOS/DNSMOS
    mkdir -p "$dnsmos_cache"
    install -m 0644 model_v8.onnx sig_bak_ovr.onnx "$dnsmos_cache/"
)
```

See the [Stage 7 implementation notes](docs/plans/eval_cli.md#stage-7--add-dnsmos-p808)
for model provenance and runtime details.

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
JiWER. On the first TER run, pywhispercpp downloads the 1.62 GB Whisper
large-v3-turbo F16 model. Evaluation verifies the file and reuses it from the
pywhispercpp cache on later runs, including offline. TER runs on CPU.

```bash
rtss.eval \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --metrics ter
```

Use `--asr_model_path` to point to a verified copy outside the cache. By default,
Whisper detects the language from each reference channel and uses it for the
paired separated channel. To apply a single language to both channels, use
`--asr_language` with a Whisper language code such as `en`. TER uses word tokens
for languages such as English and character tokens for languages such as
Mandarin and Japanese. Summaries report language-specific and overall TER
separately for T and R. Overall TER weights each language by its raw reference
VAD activity. [TER protocol](docs/evaluation-protocol.md#token-error-rate) ·
[Stage 9 implementation notes](docs/plans/eval_cli.md#stage-9--add-transcription-and-ter)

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
