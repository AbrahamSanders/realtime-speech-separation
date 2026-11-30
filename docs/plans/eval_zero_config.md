# Zero-configuration evaluation CLI implementation plan

Stages 1–5 are implemented and verified.

## Objective and scope

Provide one managed install command from a checkout. After installation,
`rtss.eval --input_dir <dir>` runs the full CPU evaluation protocol with the
supplied mixture, reference, and separated audio. The first run can use the
network to populate writable caches. Subsequent runs can score new inputs
offline using the cached models.

Build on the [evaluation CLI implementation plan](eval_cli.md). Keep metric
definitions in the [evaluation protocol](../evaluation-protocol.md) and user
instructions in the [README](../../README.md#evaluation-cli).

## Changes from the current CLI

- Provision DNSMOS models during preflight for selections that include DNSMOS.
- Install speequal with the managed environment and use its ViSQOL binding and
  bundled speech lattice model.
- Install prebuilt PESQ from conda-forge in the managed environment.
- Select Whisper by model name, defaulting to `large-v3-turbo`, and record the
  SHA-256 of the file the binding loads.
- Keep `all` as the default and `core` available for evaluation without model
  downloads. Keep backend initialization behind metric selection and input
  discovery.

## Libraries and resources

| Component | Implementation | Integration notes |
| --- | --- | --- |
| DNSMOS-P.808 | TorchMetrics and CPU ONNX Runtime | Cache both Microsoft ONNX files at the paths TorchMetrics already uses. [Current provisioning](#stage-1--provision-dnsmos-models-during-preflight) |
| ViSQOL | `speequal.visqol` | Use a binary wheel with Google's native implementation and speech lattice model. [API and release files](https://pypi.org/project/speequal/3.3.3.post1/) |
| PESQ | Prebuilt `pesq` from conda-forge | Use the same backend as the `.[eval]` extra. [Conda-forge builds](https://anaconda.org/conda-forge/pesq/files) |
| Whisper TER | `pywhispercpp` and JiWER | Download the named model from upstream `main` on a cache miss. Fingerprint the selected local file for the reports. [Binding downloader](https://github.com/absadiki/pywhispercpp/blob/v1.5.1/pywhispercpp/utils.py) |
| Silero and WeSpeaker | Packaged Silero VAD and the existing WeSpeaker downloader | Use the Silero model installed with its package and the verified WeSpeaker cache. [Model cache and selection](../../README.md#model-cache-and-selection) |

## Accepted installation decisions

- Start with Linux x86-64, glibc 2.39 or newer, and CPython 3.12 for the managed
  install. The speequal release has wheels for CPython 3.12 and 3.14 on that
  Linux baseline. Verify each target before listing it as supported. [Wheel coverage](https://pypi.org/project/speequal/3.3.3.post1/#files)
- Add speequal to the managed full-evaluation install and require a wheel for
  that package. The wheel's glibc requirement is outside Python dependency
  markers, so use the managed install to select it. Keep the plain `.[eval]`
  extra available for environments and metric subsets that can use it. [Dependency markers](https://packaging.python.org/en/latest/specifications/dependency-specifiers/#environment-markers)
- Use Conda as the reference environment manager. Conda installs PESQ before
  pip installs the evaluation extra. A self-managed install that builds PESQ
  from PyPI needs a C compiler and Python development headers.
  [Conda environment files](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html#creating-an-environment-file-manually)
- Use SHA-256 for DNSMOS asset verification and for recording model provenance.
  For Whisper, accept names supported by pywhispercpp and use the digest of its
  resolved file for provenance. A different digest produces a different
  evaluation ID through the existing configuration identity.

## Implementation stages

Stages 1, 2, and 4 can proceed independently. Stage 3 wires the ViSQOL dependency
from Stage 2 into the managed install. Stage 5 verifies the complete workflow.
Add implementation notes and checks under each stage as work lands.

### Stage 1 — Provision DNSMOS models during preflight

- Move the README's DNSMOS asset list, pinned Microsoft revision, and expected
  SHA-256 values into the evaluator. Resolve `model_v8.onnx` and
  `sig_bak_ovr.onnx` under TorchMetrics' existing non-personalized model path.
- Reuse valid cached files, including copies provisioned by the current setup.
  Download missing or invalid files into temporary files, verify their digests,
  and publish each verified file atomically. Keep incomplete files out of the
  cache when a download fails or simultaneous runs populate it.
- Open CPU sessions after both files are ready so the TorchMetrics downloader
  stays out of preflight. Record both digests in the evaluation configuration.
  Surface a download, checksum, or load failure with the affected path.

**Tests**

Cover first-run downloads, reuse without network access, missing companion
files, checksum failures, interrupted downloads, and repair of invalid files.
Assert that metric subsets excluding DNSMOS skip its preflight.

**Implementation notes**

- Preflight verifies both Microsoft models from DNS-Challenge revision
  `785ab12275d5cf9341c5e946b0eee9f8825ece3b` using the pinned SHA-256 values in
  the evaluator. The existing TorchMetrics cache serves previously provisioned
  copies when they match. Both verified digests go into the evaluation ID
  and reports. The scoring API reuses the preloaded CPU sessions.
- Publication is per file. Concurrent runs may download the same asset
  independently because each publishes only bytes with the pinned digest.
  A failed repair leaves the existing file in place and cleans up the staged
  download. Any verified file already published can be reused on retry.
  DNSMOS and WeSpeaker share this logic in the
  [model cache helper](../../src/realtime_speech_separation/evaluation/model_cache.py).

**Checks**

Ruff lint and formatting, `git diff --check`, and pytest passed in the `audio`
environment on Python 3.12.13 (268 passed, seven skipped). Offline tests covered
first-run requests, cache reuse and repair, checksum and interrupted-transfer
failures, concurrent publication, path-specific load errors, and selection
gating. The opt-in CPU smoke test scored short and long utterances using
temporary copies of the existing cached models and blocked both download paths.
The first-run download was tested with mocked responses.

### Stage 2 — Use speequal for ViSQOL

- Adapt `Visqol` to use speequal's native binding and bundled lattice model.
  Preserve the protocol's 16 kHz speech mode, padding, input span and activity
  limits, search radius, and interval outcome handling.
- Record the speequal and Protobuf versions and the digests of the native
  extension and lattice model. Record the upstream ViSQOL revision if the
  package exposes it.

**Tests**

Keep the mocked adapter tests offline. In an opt-in test, compare scores with
the current Google binding on the same eligible audio pairs and settings.
Include identical and degraded audio, confirm the model digest, and record the
observed score differences. Run speequal scoring with networking disabled.

**Implementation notes**

- The adapter uses speequal's native `VisqolApi` and initializes the bundled
  lattice model once per evaluation. It keeps the 16 kHz speech mode, search
  radius of 60, reference speech activity threshold, nine-second span limit,
  half-second edge padding, and existing interval outcomes. The direct API
  lets the adapter preload the model during preflight and reuse it across
  utterances.
- The evaluation ID and JSON reports include the speequal and Protobuf
  versions, the SHA-256 digests of the native extension and lattice model, and
  speequal's `UPSTREAM_COMMIT` when available. Wheel `3.3.3.post1` exposes
  `38d0b0163e441047d4429bf07ad09e5b9031d02c`. The bundled and legacy lattice
  files both have SHA-256
  `4bd031d6c95594ae2cd1d471aa6611bff26b3bbf816528431ff1741bcd798dc6`.
- Stage 2 documented the separate wheel install command in the README. The
  plain `.[eval]` extra is still suitable for metric selections that omit
  ViSQOL. Validation covered Linux x86-64, CPython 3.12,
  and glibc 2.39. [Wheel metadata](https://pypi.org/project/speequal/3.3.3.post1/#files)

**Checks**

Ruff lint and formatting, `git diff --check`, and pytest passed in the `audio`
environment on Python 3.12.13 (269 passed, eight skipped). The opt-in native
boundary test passed with speequal `3.3.3.post1` and Protobuf `7.34.1`. The
opt-in parity test used Protobuf `5.29.6` for both bindings and ran the legacy
Google binding in a separate process. Both tests ran with socket creation and
connection syscalls denied. A ViSQOL-only CLI run on a temporary audio triple
also scored with networking disabled. Its recording JSON and pooled summary
contained the expected provenance, and its recording CSV contained the score.

The parity test resampled and repeated speequal's packaged `CA01_01.wav`
speech clip, then added fixed-seed white noise for the degraded estimate.
Both bindings received the same 16 kHz speech pairs with the protocol padding
and lattice settings. The test allows an absolute difference of `1e-6` MOS-LQO.

| Pair | Google ViSQOL 3.3.3 | speequal 3.3.3.post1 | Absolute difference |
| --- | ---: | ---: | ---: |
| Identical | 4.446623802185059 | 4.446623802185059 | 0 |
| Degraded | 1.15140962600708 | 1.15140962600708 | 0 |

With the legacy Google binding, a compatible Protobuf release, and the
speequal wheel importable, run the native checks in a network-disabled session.
[Legacy build provenance](eval_cli.md#stage-6--add-visqol)

```bash
RTSS_TEST_VISQOL=1 RTSS_TEST_VISQOL_PARITY=1 python -m pytest -s -m metric_backend -k visqol
```

### Stage 3 — Install prebuilt PESQ

- Add a repository-root Conda environment file for the full evaluation CLI.
  Target `conda env create --file environment.eval.yml` from a checkout. Let
  Conda install Python 3.12, pip, and PESQ from conda-forge before the
  pip section installs the editable `.[eval]` extra and the speequal wheel.
  Use pip's `--only-binary=pesq,speequal` to prevent source builds for both
  packages. [Pip requirements options](https://pip.pypa.io/en/stable/reference/requirements-file-format/#global-options)

**Tests**

Create a fresh environment in a supported Linux image without a system C
compiler, Python development headers, or Bazel. Start with an empty pip wheel
cache. Verify pip uses the Conda-installed PESQ, then run `pip check`,
`rtss.eval --help`, and a CPU PESQ evaluation from the new environment.

**Implementation notes**

- From a writable checkout on Linux x86-64 with glibc 2.39 or newer, use a
  Conda installation configured for conda-forge, such as Miniforge. Miniconda's
  terms-of-service plugin can check configured Anaconda channels before it
  reads the environment file.
  [Environment file](../../environment.eval.yml)

  ```bash
  conda env create --file environment.eval.yml
  conda activate rtss-eval
  ```

- The environment is named `rtss-eval`. The file uses `nodefaults` to keep
  other configured channels out of the solve. The Conda-installed `pesq`
  satisfies the `.[eval]` requirement when pip installs the editable checkout.
  The Linux x86-64 CPython 3.12 build uses the PESQ 0.0.4 source, was compiled
  against NumPy 2, and declares `numpy>=1.25,<3` at runtime.
  [Conda-forge recipe](https://github.com/conda-forge/pesq-feedstock/blob/main/recipe/meta.yaml)

**Checks**

The managed install passed with Miniforge Conda 26.9.4 in a fresh Ubuntu
24.04.4 x86-64 root filesystem with glibc 2.39 and no C compiler, system Python
development headers, or Bazel. Conda installed Python 3.12.16, NumPy 2.5.5,
and `pesq` 0.0.4 build `py312h0ec8046_7`. With pip caching disabled, pip reused
that PESQ package and installed the speequal 3.3.3.post1 wheel. The installed
PESQ extension matched the hash recorded by Conda.

`python -m pip check` and `rtss.eval --help` passed in the new environment.
`rtss.eval --metrics pesq` on a temporary synthetic audio triple ran on CPU,
wrote the result JSON, summary JSON, and recording CSV, and reported a mean
MOS-LQO of 4.643888 on both channels. Ruff lint and formatting,
`git diff --check`, and the `audio` pytest suite passed (268 passed, eight
skipped).

### Stage 4 — Use the named Whisper model and report its actual digest

- Keep `large-v3-turbo` as the default and use `--asr_model_name` to select
  another model supported by pywhispercpp. Pass the name to its `Model`
  constructor so the binding handles downloads and cache reuse.
- Compute the SHA-256 of the path returned by the binding after initialization.
  Use the model name and file digest in the reports and evaluation identity.

**Tests**

Cover default and alternate model names, unknown names, and fingerprints of
changed model bytes. Check that a changed digest produces a new evaluation ID.

**Implementation notes**

- The CLI assumes callers select a built-in model name. It validates names
  against the binding's list and uses `Model.model_path` for the file to hash.
  Pywhispercpp owns model initialization, downloads, and cache behavior.
  [pywhispercpp model initialization](https://github.com/absadiki/pywhispercpp/blob/v1.5.1/pywhispercpp/model.py#L153)
- English-only variants such as `base.en` and `base.en-q5_1` use English for both
  channels. An explicit language override for those models must be `en`.

**Checks**

Ruff lint and formatting, `git diff --check`, and the `audio` pytest suite passed
(268 passed, eight skipped). The released pywhispercpp 1.5.1 CPU wheel passed
the opt-in transcription test with the cached `large-v3-turbo` model. A cached
`small.en` run transcribed English and reported the expected SHA-256 with HTTP
requests blocked. Download behavior comes from the binding.

### Stage 5 — Verify and document the first-run workflow

- In the clean environment from Stage 3, run `rtss.eval --input_dir <dir>` on
  temporary prepared audio triples with empty model caches and network access.
  Select inputs with eligible speech for every metric. Check the result JSON,
  pooled summary, CSV, and recorded model digests.
- Run again with the network disabled and use `--overwrite` to verify that all
  metrics can score from the populated caches. Then run normally to verify
  result reuse. Check that a separate `--metrics core` run works offline with
  empty download caches.
- Replace the README's manual DNSMOS and ViSQOL setup with a link to the
  managed install instructions, including automatic PESQ provisioning. Describe
  the verified support baseline, first-run disk and network needs, offline
  cache reuse, and optional model selection. Keep the README's general
  Python installation instructions environment-manager neutral.

**Implementation notes**

- Used the installed [Stage 3 environment](#stage-3--install-prebuilt-pesq)
  on the Ubuntu 24.04.4 host for the runtime checks. The environment occupied
  4.1 GiB. The default downloads totaled 1.73 GB across the two DNSMOS files,
  WeSpeaker, and Whisper.
- Used one prepared 7.8-second stereo triple as the smoke fixture because it
  produced scores for every metric on both channels. The target came from
  whisper.cpp's JFK sample with shorter pauses so enough detected speech
  fell within one utterance. The residual used two copies of speequal's
  `CA01_01.wav` speech clip. The mixture summed both channels, and the
  separation estimate added low-level crosstalk and fixed-seed noise. The
  full and core runs used separate temporary input directories and homes.
- The README now directs full evaluations to the managed install and describes
  first-run downloads, disk space, offline use, and model selection. The
  ViSQOL preflight error points to the same instructions.
  [Managed install](../../README.md#managed-install-for-full-evaluation)

**Checks**

- `python -m pip check` and `rtss.eval --help` passed in the managed environment.
  The default `rtss.eval --input_dir <dir>` run populated empty model caches
  and scored all ten metrics on both channels. The recording JSON, pooled
  summary, and CSV agreed on the evaluation ID, scored counts, and metric
  values. The summary reported zero invalid recordings and zero failures.
- The recording and summary model digests matched independently computed
  SHA-256 hashes of all four downloaded models and the packaged Silero VAD and
  ViSQOL lattice models. The downloaded Whisper model's SHA-256 was
  `1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69`.
  The separately recorded ViSQOL extension digest also matched its file.
- With socket creation and connections blocked, `--overwrite` recomputed all
  ten metrics on both channels from the populated caches and wrote a
  byte-identical recording JSON. The next run used the same network block
  and omitted `--overwrite`. Its summary reported `reused: 1`, and the
  recording JSON kept its inode, modification time, and SHA-256.
- Under the same network block, `--metrics core` scored all five metrics on
  both channels from an empty model cache. The reports marked the evaluation
  partial and recorded only the packaged Silero VAD digest. The download
  caches remained empty.
- Ruff lint and formatting, `git diff --check`, and pytest passed in the
  development checkout (268 passed, eight skipped).

## Validation during implementation

Run the repository checks described in [AGENTS.md](../../AGENTS.md#code-and-checks).
Keep routine tests offline and CPU-only. Run real backend scoring, the clean
install, and the first-download smoke tests on demand. Use temporary audio,
environment, and cache locations so existing assets cannot mask setup failures.
