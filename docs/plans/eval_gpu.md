# Optional GPU support for the evaluation CLI implementation plan

Stage 1 is implemented, verified, and reviewed. Resume with
[Stage 2 — Enable CUDA sessions for DNSMOS and WeSpeaker](#stage-2--enable-cuda-sessions-for-dnsmos-and-wespeaker).

## Objective and scope

Add an opt-in `--gpu` flag to [`rtss.eval`](../../src/realtime_speech_separation/eval_cli.py).
Omitting the flag runs evaluation on CPU. Passing it runs the selected
CUDA-capable components on `cuda:0`, the first device visible to the process.
The scheduler, container, or caller controls which device that is through
`CUDA_VISIBLE_DEVICES`. In this example, CUDA exposes GPU 2 as `cuda:0`.
[CUDA device enumeration](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices)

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
- Provide a one-command managed CUDA install for the full evaluation protocol.
  Keep the managed CPU environment available and use the same `.[eval]` extra
  for both environments.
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
| Whisper TER | CUDA build of pywhispercpp | Enable CUDA and flash attention when constructing the Whisper context. Keep the binding's NumPy waveform input and JiWER scoring on CPU. [CUDA build](https://github.com/absadiki/pywhispercpp/tree/v1.5.1#nvidia-gpu-support) · [Context options](https://github.com/absadiki/pywhispercpp/blob/v1.5.1/pywhispercpp/model.py#L79-L105) |
| ViSQOL | CPU | The bundled speequal binding exposes speech scoring through Google's native API. Its TFLite quality mapper uses XNNPACK, and the API offers no CUDA device setting. [ViSQOL API](https://github.com/google/visqol/blob/master/README.md#python-api-usage) · [Quality mapper](https://github.com/google/visqol/blob/38d0b0163e441047d4429bf07ad09e5b9031d02c/src/tflite_quality_mapper.cc#L459-L526) |
| STOI, STOI improvement, PESQ, and speech activity counts | CPU | Keep pystoi, native PESQ, and activity counting over the VAD intervals. Audio loading, resampling, interval bookkeeping, and reporting also stay on CPU. |

## Implementation stages

### Stage 1 — Add the CLI flag and place the PyTorch workloads

- Add `--gpu` as an argparse `store_true` flag and pass it to a keyword-only
  `gpu=False` option in `create_pipeline`. Keep imports lazy and the CPU path
  free of CUDA availability checks. For a nonempty GPU run, check CUDA before
  model downloads and use `torch.device("cuda:0")`. Pass ordinal `0` to
  backends that take an integer device index.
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

**Implementation notes**

- Stage 1 supports `rtss.eval --input_dir eval_inputs --metrics core --gpu` and
  custom selections of the core metrics, PESQ, and ViSQOL. The explicit CUDA request
  treats DNSMOS, WeSpeaker, and TER as unavailable until their CUDA adapters
  are implemented. Any selection containing one of them, including `all`, fails
  before model initialization. PESQ, STOI, ViSQOL, and speech activity counts
  use their CPU implementations.
- CUDA preflight places the packaged Silero JIT model on the resolved device.
  Opt-in pytest checks verify CUDA execution across consecutive channels,
  including silence and a partial final window. The packaged Silero 6.2.1 JIT
  model handles recurrent state placement after the helper resets each channel.
  Scoring uses the existing thresholds and padding.
- VAD and SI-SDR settings record `cpu` or `cuda:0` for evaluation identities.
  CPU reports retain their existing identities when versions and model bytes
  match.
- Run the opt-in backend tests with the selected GPU exposed as `cuda:0`.

  ```bash
  RTSS_TEST_EVAL_CUDA=1 python -m pytest -k 'real_silero_cuda or real_si_sdr_cuda'
  ```

**Checks**

Ruff lint and formatting, `git diff --check`, and pytest passed in `audio`
on Python 3.12.13 (275 passed, 10 skipped). Both opt-in CUDA checks passed
with PyTorch 2.13.0+cu130, TorchMetrics 1.8.2, and Silero 6.2.1 on an H200 NVL
exposed as `cuda:0` through `CUDA_VISIBLE_DEVICES=1`.
With CUDA visibility disabled, the CLI exited with status 1 before writing reports.

A `core` smoke test used temporary copies of the dev-set triple for
`CallHome_jpn/2234/target_channel_1/100.wav`. CPU and CUDA runs produced separate
reports with the same model digest. A repeated CUDA run reused its result. On
this triple, CUDA VAD included one additional 64 ms interval at the end of the
residual reference, adding one activity false negative. The eligible SI-SDRi
and overlap SI-SDRi intervals matched, and their improvements differed by at
most 0.000005 dB. STOI and STOI improvement matched exactly. For the 60-second
target reference, the median of five warmed VAD calls was 0.318 s on CPU and
0.292 s on CUDA, including the timestamp helper's per-window scalar reads.

### Stage 2 — Enable CUDA sessions for DNSMOS and WeSpeaker

- Keep one `.[eval]` extra and move its `onnxruntime` dependency to
  [the managed CPU environment](../../environment.eval.yml). For self-managed
  installs that use DNSMOS or WeSpeaker, document choosing exactly one wheel.
  Use `onnxruntime` for CPU or `onnxruntime-gpu` for CUDA. Both expose
  `CPUExecutionProvider` when the wheel imports successfully. Report a
  missing or unloadable ONNX runtime during preflight for the affected metric.
  [ONNX Runtime installation](https://onnxruntime.ai/docs/install/) · [Wheel import regression and fix](https://github.com/microsoft/onnxruntime/issues/29500)
- Add a managed CUDA environment definition for Linux x86-64, glibc 2.39 or
  newer, and Python 3.12. Use the managed CPU setup's prebuilt PESQ and
  speequal packages. Provision CUDA builds of PyTorch and TorchAudio and
  install `onnxruntime-gpu` with matching CUDA and cuDNN libraries. The host
  supplies a compatible NVIDIA driver. The ONNX Runtime wheels share an
  import namespace, so install one distribution per environment.
  [Managed CPU install](eval_zero_config.md#stage-3--install-prebuilt-pesq) · [Conda CUDA packages](https://conda-forge.org/docs/user/cuda/) · [ONNX Runtime CUDA compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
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
- For WeSpeaker, request the CUDA provider with device ordinal `0`.
  Keep the existing checks on the downloaded or user-supplied ONNX export and
  the existing CPU feature extractor. Record the active provider for both ONNX
  adapters in their CUDA execution settings.

**Tests**

Cover provider and ordinal forwarding, missing CUDA providers, provider
initialization that falls back to CPU, runtime failure handling, and DNSMOS
session reuse with mocked runtimes. Run `python -m pip check` in fresh managed
CPU and CUDA environments. Verify CPU scoring with the GPU wheel
on a host without an available GPU and CUDA scoring on a GPU host. Use ONNX
Runtime profiling on demand to verify CUDA kernels run in both DNSMOS sessions
and the WeSpeaker session.

### Stage 3 — Enable CUDA Whisper for TER

- Provide one setup command that creates the managed CUDA environment,
  provisions the CUDA toolkit and build tools, and builds a supported
  pywhispercpp release with `GGML_CUDA=1`. Build and install the CUDA wheel
  before installing `.[eval]` so the extra reuses the build. Document the
  equivalent source build for self-managed installs that use CUDA TER.
  [pywhispercpp installation](https://github.com/absadiki/pywhispercpp/tree/v1.5.1#installation)
- Build Whisper context options per instance. In CUDA mode set `use_gpu=True`,
  `gpu_device=0`, and `flash_attn=True`. Keep `use_gpu=False` and
  `flash_attn=False` on CPU for comparable TER results. Record the flash
  attention setting in evaluation provenance and preserve the existing
  decoding, model cache, and reference-channel language settings.
  [Whisper context defaults](https://github.com/ggml-org/whisper.cpp/blob/f24588a/src/whisper.cpp#L3311-L3321)
- Check actual CUDA placement during model initialization. The binding accepts
  `use_gpu=True` even when whisper.cpp can only use CPU. Use the binding's native
  initialization diagnostics to verify CUDA model buffers and backend startup,
  which distinguish a successful CUDA load from a build capability report.
  Surface an actionable preflight error for a CPU-only build or failed CUDA
  initialization. [Binding initialization](https://github.com/absadiki/pywhispercpp/blob/v1.5.1/pywhispercpp/model.py#L351-L365) · [Native backend initialization](https://github.com/ggml-org/whisper.cpp/blob/f24588a/src/whisper.cpp#L1204-L1266) · [Model buffers](https://github.com/ggml-org/whisper.cpp/blob/f24588a/src/whisper.cpp#L1704-L1714)

**Tests**

Mock both context modes, a CPU-only build, and native CUDA initialization
failure. With a CUDA build and cached model, verify actual offload, flash
attention execution, reference language detection, and paired transcription.
Exercise CPU mode with the same build to verify CPU scoring. Check backend
placement when the CUDA flash attention kernel is unavailable. The ggml
scheduler can place an unsupported operation on another backend, so verify
placement directly. [ggml scheduler](https://github.com/ggml-org/whisper.cpp/blob/f24588a/ggml/src/ggml-backend.cpp#L1063-L1091)

### Stage 4 — Verify reports and document the workflow

- Feed verified device and provider settings into `EvaluationConfig` for CUDA
  runs. Preserve current CPU identities when backend versions and model bytes
  match. Use the existing result paths and reuse checks so `--overwrite` applies
  to the current evaluation ID. Record logical execution settings independently
  of the shell's raw `CUDA_VISIBLE_DEVICES` value.
- On a temporary prepared audio triple, run both the full protocol and `core`
  with `--gpu`. Compare CPU and CUDA coverage, VAD boundaries, numeric scores
  within backend-specific tolerances, and Whisper transcripts and edit counts.
  Record observed differences, timings, and peak VRAM for the full run, since
  the models stay resident together while scoring runs sequentially. Verify CPU
  and CUDA reports coexist, model digests agree, and a repeat run reuses
  results for its own mode.
- Run the managed CUDA setup from a fresh environment and empty wheel cache.
  Verify it installs prebuilt PESQ and speequal, builds CUDA Whisper, and
  completes the full `--gpu` run with the default metric selection.
- Launch a smoke test with a single GPU exposed through `CUDA_VISIBLE_DEVICES`
  and verify each CUDA backend uses the device visible as ordinal `0`.
- Update the [README](../../README.md#evaluation-cli) and
  [architecture](../architecture.md#evaluation-pipeline) with the flag,
  verified managed CPU and CUDA install commands, the CUDA host requirements,
  environment-controlled GPU selection, and the components that run on CPU
  in a CUDA evaluation.

## Validation during implementation

Run the [repository checks](../../AGENTS.md#code-and-checks) in `audio` and
keep routine tests offline and CPU-only. Run real CUDA checks on demand.
Follow the [GPU etiquette](../../AGENTS.md#gpu-etiquette), run `nvidia-smi`
first, and restrict the smoke test to the least busy GPU with
`CUDA_VISIBLE_DEVICES`. Use `--input_filter` and `--overwrite` on temporary
copies of test audio for recomputation, then omit `--overwrite` to check reuse.
