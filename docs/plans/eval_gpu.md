# Optional GPU support for the evaluation CLI implementation plan

## Objective and scope

Add an opt-in `--gpu` flag to [`rtss.eval`](../../src/realtime_speech_separation/eval_cli.py).
Omitting the flag runs evaluation on CPU. Passing it uses the default CUDA
device for the selected components that support CUDA. The scheduler, container,
or caller controls device visibility through `CUDA_VISIBLE_DEVICES`.

```bash
CUDA_VISIBLE_DEVICES=2 rtss.eval --input_dir eval_inputs --gpu
```

Build on the [evaluation CLI](eval_cli.md) and [zero-configuration evaluation](eval_zero_config.md)
plans. Keep model assets, metric definitions, interval rules, and aggregation
consistent with the [evaluation protocol](../evaluation-protocol.md). Evaluation
continues to process mixtures sequentially and reuse reference work across
separations.

## Changes from the current CLI

- Resolve CPU or CUDA once during pipeline preflight, after discovering work.
  Initialize the selected metric families and the Silero VAD shared by all
  selections. `--help` and empty selections work without a CUDA runtime.
- Treat `--gpu` as an explicit CUDA request. If CUDA or a selected component's
  CUDA backend is unavailable, exit nonzero before writing results and name
  the component and the setup needed. CPU-only components still score normally.
- Record the verified execution mode in the existing adapter settings used by
  reports and evaluation IDs. CPU and CUDA results for the same inputs can
  coexist, and each mode can reuse its own compatible results.

## Libraries and resources

| Component | Execution with `--gpu` | Integration notes |
| --- | --- | --- |
| Silero VAD | CUDA PyTorch JIT | Move the packaged model and input waveform to the same device. Keep Silero's timestamp helper and per-channel state reset. [Silero timestamp implementation](https://github.com/snakers4/silero-vad/blob/v6.2.1/src/silero_vad/utils_vad.py) |
| SI-SDRi and overlap SI-SDRi | CUDA PyTorch | The shared SI-SDR adapter already uses TorchMetrics tensor operations. Move its estimate and reference tensors together. Keep the existing silence checks and score conversion. [TorchMetrics SI-SDR](https://github.com/Lightning-AI/torchmetrics/blob/v1.8.2/src/torchmetrics/functional/audio/sdr.py#L182-L217) |
| DNSMOS-P.808 | CUDA ONNX Runtime | Both Microsoft ONNX models used by TorchMetrics run through `CUDAExecutionProvider`. Windowing and mel feature computation stay on CPU. [TorchMetrics DNSMOS](https://github.com/Lightning-AI/torchmetrics/blob/v1.8.2/src/torchmetrics/functional/audio/dnsmos.py) |
| WeSpeaker | CUDA ONNX Runtime | Run the embedding model through `CUDAExecutionProvider`. Keep Kaldi filterbanks, prototype construction, and cosine scoring on CPU. [WeSpeaker ONNX example](https://github.com/wenet-e2e/wespeaker/blob/fb2325c1769958ccf979667862193419c9fc0551/wespeaker/bin/infer_onnx.py) |
| Whisper TER | CUDA build of pywhispercpp | Enable CUDA when constructing the Whisper context. Keep the binding's NumPy waveform input and JiWER scoring on CPU. [CUDA build](https://github.com/absadiki/pywhispercpp/tree/v1.5.1#nvidia-gpu-support) · [Context options](https://github.com/absadiki/pywhispercpp/blob/v1.5.1/pywhispercpp/model.py#L79-L105) |
| ViSQOL | CPU | The bundled speequal binding exposes speech scoring through Google's native API. Its TFLite quality mapper uses XNNPACK, and the API offers no CUDA device setting. [ViSQOL API](https://github.com/google/visqol/blob/master/README.md#python-api-usage) · [Quality mapper](https://github.com/google/visqol/blob/38d0b0163e441047d4429bf07ad09e5b9031d02c/src/tflite_quality_mapper.cc#L459-L526) |
| STOI, STOI improvement, PESQ, and speech activity counts | CPU | Keep pystoi, native PESQ, and activity counting over the VAD intervals. Audio loading, resampling, interval bookkeeping, and reporting also stay on CPU. |

## Implementation stages

### Stage 1 — Add the CLI flag and place the PyTorch workloads

- Add `--gpu` as an argparse `store_true` flag and pass it to a keyword-only
  `gpu=False` option in `create_pipeline`. Keep imports lazy and the CPU path
  free of CUDA availability checks. For a nonempty GPU run, check CUDA before
  model downloads and resolve `torch.device("cuda")`. Translate it to the
  process-local CUDA ordinal from PyTorch only for backends that require an
  integer. GPU visibility and selection belong to the runtime environment.
- Move the existing packaged Silero JIT model and the full-channel tensor to
  the resolved device. Verify multi-window execution after state reset on the
  supported Silero build. Reuse the existing timestamp helper and keep its
  thresholds, padding, and sample-based intervals. The helper reads one scalar
  per frame, so measure its CUDA runtime as part of validation.
- Pass the device to the shared SI-SDR adapter for both SI-SDRi metrics. Put
  the float32 reference and estimate on that device and return the same scalar
  score outcome to the pipeline. Keep the existing zero-energy handling.

**Tests**

Use fakes to cover flag parsing, CPU defaults, unavailable CUDA, empty
selections, device propagation, and metric selection. Add opt-in checks for
Silero across consecutive channels, silence, and a partial final frame, and
SI-SDR parity on fixed audio with eligible utterance and overlap intervals.

### Stage 2 — Enable CUDA sessions for DNSMOS and WeSpeaker

- Give `.[eval]` and a sibling `.[eval-gpu]` extra the same common evaluation
  dependencies, with `onnxruntime` in the CPU extra and `onnxruntime-gpu` in the
  CUDA extra. Keep the existing managed CPU install. Start validation in a
  fresh Linux x86-64 Python 3.12 environment with compatible CUDA builds of
  PyTorch and TorchAudio, matching CUDA and cuDNN libraries for ONNX Runtime,
  and the existing full-evaluation PESQ and speequal packages. Use one ONNX
  Runtime distribution per environment because the wheels share the import
  namespace. [ONNX Runtime package diagnostics](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/__init__.py) · [CUDA compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- For selected ONNX components, make the compatible CUDA libraries available
  before session construction and check for `CUDAExecutionProvider`. On each
  session, verify CUDA is the first active provider and disable automatic
  session-wide fallback during scoring. ONNX Runtime may assign individual
  unsupported graph operations to CPU. Keep `CPUExecutionProvider` explicit
  on the CPU path. [ONNX Runtime session API](https://onnxruntime.ai/docs/api/python/api_summary.html#onnxruntime.InferenceSession)
- For DNSMOS, preload and validate both verified models using the same paths,
  indexed `torch.device`, and thread arguments that the TorchMetrics scoring
  call uses to look up its sessions. Verify scoring reuses those CUDA sessions
  and that the supported ONNX Runtime release accepts TorchMetrics' CUDA
  `OrtValue` feeds. Keep input audio and mel computation on CPU. Read the
  ONNX Runtime version from the imported module so provenance works with either
  wheel. [TorchMetrics session and scoring code](https://github.com/Lightning-AI/torchmetrics/blob/v1.8.2/src/torchmetrics/functional/audio/dnsmos.py)
- For WeSpeaker, request the CUDA provider with the same process-local ordinal.
  Keep the existing checks on the downloaded or user-supplied ONNX export and
  the existing CPU feature extractor. Record the active provider for both ONNX
  adapters in their CUDA execution settings.

**Tests**

Cover provider and ordinal forwarding, missing CUDA providers, provider
initialization that falls back to CPU, runtime failure handling, and DNSMOS
session reuse with mocked runtimes. Run `python -m pip check` and score in both
modes with the GPU wheel as the only ONNX Runtime distribution. Use ONNX Runtime
profiling on demand to verify CUDA kernels run in both DNSMOS sessions and the
WeSpeaker session.

### Stage 3 — Enable CUDA Whisper for TER

- Document a `GGML_CUDA=1` source build of a supported pywhispercpp release for
  CUDA TER. Make this setup a requirement only for GPU selections that include
  `ter`. Keep the CPU wheel usable by default. [pywhispercpp installation](https://github.com/absadiki/pywhispercpp/tree/v1.5.1#installation)
- Build Whisper context options per instance. Set `use_gpu` from the selected
  execution mode and pass the process-local CUDA ordinal as `gpu_device` in
  CUDA mode. Keep the existing flash attention, decoding, model cache, and
  reference-channel language settings.
- Check actual CUDA placement during model initialization. The binding accepts
  `use_gpu=True` even when whisper.cpp can only use CPU. Use the binding's native
  initialization diagnostics to verify CUDA model buffers and backend startup,
  which distinguish a successful CUDA load from a build capability report.
  Surface an actionable preflight error for a CPU-only build or failed CUDA
  initialization. [Binding initialization](https://github.com/absadiki/pywhispercpp/blob/v1.5.1/pywhispercpp/model.py#L351-L365) · [Native backend initialization](https://github.com/ggml-org/whisper.cpp/blob/f24588a/src/whisper.cpp#L1204-L1266) · [Model buffers](https://github.com/ggml-org/whisper.cpp/blob/f24588a/src/whisper.cpp#L1704-L1714)

**Tests**

Mock both context modes, a CPU-only build, and native CUDA initialization
failure. With a CUDA build and cached model, verify actual offload, reference
language detection, and paired transcription. Exercise CPU mode with the same
build to verify that omitting `--gpu` disables Whisper offload.

### Stage 4 — Verify reports and document the workflow

- Feed verified device and provider settings into `EvaluationConfig` for CUDA
  runs. Preserve current CPU identities when backend versions and model bytes
  match. Use the existing result paths and reuse checks so `--overwrite` applies
  to the current evaluation ID. Record logical execution settings independently
  of the shell's raw `CUDA_VISIBLE_DEVICES` value.
- On a temporary prepared audio triple, run both the full protocol and `core`
  with `--gpu`. Compare CPU and CUDA coverage, VAD boundaries, numeric scores
  within backend-specific tolerances, and Whisper transcripts and edit counts.
  Record observed differences and timings. Verify CPU and CUDA reports coexist,
  model digests agree, and a repeat run reuses results for its own mode.
- Launch a smoke test with a single GPU exposed through `CUDA_VISIBLE_DEVICES`
  and verify each CUDA backend uses the device visible as ordinal `0`.
- Update the [README](../../README.md#evaluation-cli) and
  [architecture](../architecture.md#evaluation-pipeline) with the flag,
  verified CUDA installation instructions, environment-controlled GPU
  selection, and the list of components that run on CPU in a CUDA evaluation.

## Validation during implementation

Run the [repository checks](../../AGENTS.md#code-and-checks) in `audio` and
keep routine tests offline and CPU-only. Run real CUDA checks on demand.
Follow the [GPU etiquette](../../AGENTS.md#gpu-etiquette), run `nvidia-smi`
first, and restrict the smoke test to the least busy GPU with
`CUDA_VISIBLE_DEVICES`. Use `--input_filter` and `--overwrite` on temporary
copies of test audio for recomputation, then omit `--overwrite` to check reuse.
