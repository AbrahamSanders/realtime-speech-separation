# Baseline inference implementation plan

Stages 1–5 are implemented. Stage 6 is pending.

## Objective and scope

Add four entry points under `scripts/baselines/` for FastDialogueSidon,
DialogueSidon2, Kezek, and WeSep Real-TSE. Run each in its own environment with
its official inference pipeline on the default CUDA device. WeSep exposes both
the causal and non-causal checkpoints through one entry point.
Provide one `<baseline>_setup.sh` alongside each inference script to create the
environment, clone upstream, install the baseline dependencies and RTSS, and
print the inference command. Add each setup script in its baseline's stage.
[Baseline specification](../evaluation-baselines.md)

Discover mixture and enrollment audio recursively and write a separated WAV next
to each pair. Write one `args_<hash>.json` per inference configuration at the
input root. Duplex outputs place the enrollment-matched target on the left and
write the scores in an enrollment matching log. WeSep produces a mono target.
The existing `rtss.eval` CLI can then group and evaluate all five configurations
alongside RTSS output. [Evaluation protocol](../evaluation-protocol.md) ·
[Evaluation CLI](../../src/realtime_speech_separation/eval_cli.py)

## Documentation

Keep the baseline specification focused on requirements. Record each stage's
implementation decisions, dependencies, tested setup and invocation commands,
and verification results in that stage's implementation notes.
[Baseline specification](../evaluation-baselines.md)

## Changes from current inference

- Reuse `get_audio_files` for recursive discovery, companion-file exclusions, and
  case-insensitive `--input_filter` matching. Form pairs using adjacent
  `<stem>_enrollment<extension>` files. Report selected mixtures without
  enrollment and skip them. Report an empty selection without loading any
  models.
  [Audio discovery](../../src/realtime_speech_separation/utils/data_utils.py)
- Extract the sorted-JSON hashing and args-record writing from
  `get_inference_args_hash` into a helper accepting a resolved argument
  mapping. Keep the existing RTSS caller, payload, and eight-character hashes
  compatible. The baseline entry points use the shared utility directly.
  [Hash helper](../../src/realtime_speech_separation/utils/cli_utils.py) ·
  [RTSS inference CLI](../../src/realtime_speech_separation/inference_cli.py)
- Give all four scripts `--input_dir`, `--input_filter`, and `--overwrite`.
  Each standalone script discovers its inputs using the baseline pairing utility,
  records its inference settings, calls the upstream pipeline, and saves the
  results. The upstream pipeline handles model loading, preprocessing,
  resampling, and chunking.

## Libraries and resources

Have each setup script clone the official repository outside the input tree
and create a dedicated Conda environment, starting with Python 3.12.
Record the upstream package version, weights revision or digest, and working
Python/CUDA setup. Have each script install RTSS with
`python -m pip install -e .` from the RTSS root. Use the upstream runtime
dependencies and install the matching backend only in the duplex environments.
Keep RTSS extras and backend dependencies out of the base package.
[Installation](../../README.md#installation)

| Script | Upstream inference | Expected output |
| --- | --- | --- |
| `fastdialoguesidon.py` | Triton runtime and the FastDialogueSidon weights bundle. [Quick start](https://github.com/higurashi-ai/FastDialogueSidon#quick-start) | Stereo, 24 kHz |
| `dialoguesidon2.py` | `sidon.dialoguesidon2.infer` and the DialogueSidon2 release bundle. [Inference](https://github.com/sarulab-speech/Sidon/#inference-1) | Stereo, 24 kHz |
| `kezek.py` | `Kezek.from_pretrained` with `manifestro/kezek-v1` and the CLI audio loader. [Upstream usage](https://github.com/Manifestro/kezek#use) | Stereo, 16 kHz |
| `wesep_real_tse.py` | WeSep's extractor with `tfmap_context_100` or `tfmap_context_causal_100` and the settings from `evaluate.py`. [Inference](https://github.com/REAL-TSE/wesep-real-tse#3-run-inference) | Mono, 16 kHz with the supplied inference settings |

## Script conventions

- Hash the resolved conditions that affect output, including baseline name,
  installed upstream package version where available, model revision or digest,
  checkpoint or variant, backend options, effective seed where used, and the
  enrollment-matching model and settings for duplex runs. Record the tested
  source commit in the setup script and stage notes. Exclude `--input_dir`,
  `--input_filter`, and `--overwrite` from the hash so selections and retries
  share the same identity.
- Save `<stem>_separated_<hash>.wav` beside the mixture. For duplex runs, write
  the enrollment matching log as `<stem>_separated_<hash>_enroll_matching.json`.
  Interleave upstream mono tracks with matching rates and frame counts when a
  stereo WAV is needed. Keep the native sample rate and timing.
- Skip pairs whose WAV and required enrollment matching log already exist. Use
  `--overwrite` to regenerate them with the same inference hash.
- Run each separator on the default visible CUDA device.

## Implementation stages

Stage 1 provides discovery and provenance utilities. Stage 2 adds the first
standalone script and the enrollment matcher. Stages 3 and 4 reuse the matcher
in their own scripts. Stage 5 adds both WeSep checkpoints. Stage 6 verifies
evaluation of their outputs. Record the setup and smoke checks in each stage
as it lands.

### Stage 1 — Add discovery and inference provenance

- Add a utility under `scripts/baselines/` for recursive mixture and enrollment
  pairing using `get_audio_files`. Return the paths for each script to process.
- Extract the RTSS argument record writer so each script can give it its own
  settings. Keep the eight-character hash format and preserve the RTSS
  `llm_model_path` entry through its existing helper.
- Smoke-check discovery and the known RTSS hash in a temporary directory.

**Implementation notes**

- `get_mixture_enrollment_pairs` returns sorted paths. It uses the mixture's
  exact extension for the neighboring enrollment. An orphan is reported and
  skipped. [Baseline pairing utility](../../scripts/baselines/baseline_utils.py)
- `write_inference_args` hashes the settings supplied by the caller and saves
  `args_<hash>.json` at the input root. Each standalone script supplies its own
  model settings and handles output paths and reuse.
  [Provenance utility](../../src/realtime_speech_separation/utils/cli_utils.py)
- A temporary-directory smoke check confirmed nested discovery, case-insensitive
  filtering, and stable hashes for reordered settings. Changing the checkpoint
  changed the baseline hash. The known RTSS payload kept hash `084ca796` and its
  `llm_model_path` entry. Ruff and the existing pytest suite passed.

### Stage 2 — Add enrollment matching and FastDialogueSidon

- Use the existing multilingual WeSpeaker ONNX model and 16 kHz embedding
  frontend as the proposed common matcher. Reuse its extraction path with
  compatible TorchAudio and CPU ONNX Runtime installed directly in each duplex
  environment. Load one matcher per invocation. Embed the enrollment and each
  complete separated channel. The evaluator's VAD and utterance selection are
  specific to scoring. [WeSpeaker adapter](../../src/realtime_speech_separation/evaluation/speaker.py)
- Implement one path-based matcher that reads the two-channel WAV, computes
  raw cosine scores in original left/right order, and writes both scores, the
  selected original channel, and whether a swap occurred to the enrollment
  matching log.
  Swap the samples in place on the WAV when the right channel wins,
  preserving its rate, frame count, and WAV subtype. Keep the original order
  on exact ties. Record `null` for a silent output channel and use the other
  channel if it has a valid score. Fail the pair for unusable enrollment, no
  valid score, or embedding errors.
- Add `fastdialoguesidon.py` with the upstream Triton loader and inference
  pipeline. Interleave the native PCM tracks in memory. Validate the original
  duration at or below 120 seconds before loading, because the upstream loader
  can truncate longer inputs. Wire `--seed` to the runtime RNG before each selected pair so resumed
  and filtered runs can reproduce the same per-pair seed.
  [Reference runner](https://github.com/higurashi-ai/FastDialogueSidon/blob/main/triton/scripts/run.py) ·
  [Triton runtime](https://raw.githubusercontent.com/higurashi-ai/FastDialogueSidon/main/triton/src/fds_triton/runtime.py)
- Add `fastdialoguesidon_setup.sh` to provision the environment. Resolve the
  model bundle in-process through the Hugging Face Hub cache or a local
  directory supplied with `--model_path`.
- In a fresh Triton environment, run the common smoke test with `--seed=42`.
  Inspect both cosine scores and confirm that the selected source track is
  stored on the left. Check that an input just over 120 seconds is rejected
  before the upstream loader runs.

**Implementation notes**

- The runner uses the upstream FP16 Triton settings with 10-second CUDA graph
  buckets and batch size one. It defaults to `--seed 42` and resets the RNG
  for each pair. The hash covers the seed, installed `fds-triton` version,
  Hub snapshot revision or local bundle file digests, backend versions, and
  matching settings. The setup script uses pip to clone and install the `triton`
  subdirectory at the tested commit `da37ddda3485a3c0704dc9333f891aca1ef0ba52`.
  Pip uses a temporary checkout for this installation.
  [Runner](../../scripts/baselines/fastdialoguesidon.py)
- The matcher runs the pinned multilingual WeSpeaker ONNX model on CPU. It
  averages multichannel enrollment to mono and embeds the enrollment and
  each whole separated channel at 16 kHz. It records `null` for all-zero
  channels and keeps ties in native order. Unusable enrollment, two silent
  output channels, and embedding errors fail the pair. The enrollment matching
  log records `cosine_scores.left` and `cosine_scores.right` in original channel
  order, `selected_original_channel`, and `swapped`. Librosa loads float32
  audio for matching and retains float64 samples for PCM32 and double WAVs
  that may be swapped. The runner writes the interleaved PCM16 WAV directly,
  invalidates any old log before replacing the WAV, and writes the new log
  after matching succeeds. If writing or matching fails, it removes the
  incomplete output WAV.
  [Matcher](../../scripts/baselines/enrollment_matching.py)

**Setup and invocation**

Run the setup script from the RTSS root. It defaults to
`output/baselines/fastdialoguesidon` and accepts an alternate install directory.
It uses Python 3.12, CUDA 13.0 builds of PyTorch and TorchAudio, and installs
TorchCodec and FFmpeg for inputs outside the upstream PCM16 fast path.
[Setup script](../../scripts/baselines/fastdialoguesidon_setup.sh)

```bash
bash scripts/baselines/fastdialoguesidon_setup.sh
```

The matcher uses the verified WeSpeaker cache shared with evaluation. It
downloads the export on a cache miss. [WeSpeaker cache](../../README.md#model-cache-and-selection)

Follow the common smoke test to copy the sample and select a GPU. `--model_path`
accepts a local bundle directory or a Hugging Face model ID and defaults to
`higurashi-ai/FastDialogueSidon`. Hugging Face Hub downloads and caches the
required files in-process. `--input_filter` accepts one or more case-insensitive
mixture path substrings. A run reuses a pair when its WAV and enrollment
matching log both exist. Use `--overwrite` to regenerate the pair.

```bash
conda run --no-capture-output --prefix output/baselines/fastdialoguesidon/env \
    python scripts/baselines/fastdialoguesidon.py \
    --input_dir /path/to/temporary/inputs \
    --input_filter CallFriend_eng_n/6952/target_channel_0/29.wav \
    --seed=42 --overwrite
```

**Verification**

- The setup script created a fresh Python 3.12 environment with PyTorch and
  TorchAudio 2.11.0 for CUDA 13.0, Triton 3.6.0, Transformers 5.25.1,
  TorchCodec 0.11.0, FFmpeg 7.1.1, and CPU ONNX Runtime 1.32.0. `pip check`
  passed. TorchCodec loaded FFmpeg from that environment. The H200 smoke
  test populated an empty Hugging Face cache with model revision
  `daa52c2df05813cb7295cd77d85cd485b810fdc6` and reused the checksum-verified
  WeSpeaker model from the local evaluation cache.
- A fresh run of the pip Git installer passed `pip check` and imported
  `fds-triton` 0.1.0 from the environment at the pinned commit. Pip cleaned up
  its source checkout after installation.
- With seed 42, the copied CallFriend sample produced a 24 kHz stereo PCM16
  WAV with 1,440,000 frames and provenance hash `7738a3da`. Native left and
  right scored `0.4879793` and `0.1219771`, so native left stayed on the left.
  Reuse worked with the Hub offline and CUDA hidden. Overwrite regenerated
  byte-identical output under the same hash. The cached bundle also resolved
  as a local model directory. A mixture of 960,001 frames at 8 kHz failed
  before model or waveform loading. CPU checks verified exact PCM32 swaps,
  ties, and silence. Ruff lint and format passed, and pytest reported 296
  passed and 11 skipped.

### Stage 3 — Add DialogueSidon2

- Add `dialoguesidon2.py` around the official inference module and confirm
  CUDA placement. Pass the whole mixture through its native resampling,
  30-second windows, 5-second overlap, channel alignment, and crossfades.
  Let the upstream pipeline handle the input length. Combine the two native
  tracks and apply the shared matcher.
  [DialogueSidon2 inference](https://github.com/sarulab-speech/Sidon/#inference-1)
- In a fresh Sidon environment, run the common smoke test on the full
  60-second mixture and verify the aligned stereo WAV and enrollment matching
  log at the expected paths.

**Implementation notes**

- The runner loads the official release once on the first visible GPU
  (`cuda:0`) and passes each full recording to `sidon.dialoguesidon2.infer.separate`.
  Sidon handles audio preparation, 30-second windows, nominal 5-second overlaps,
  channel alignment, and crossfades. It anchors the last window to the end of
  the recording, which can increase the last overlap. The model predicts both
  tracks in a deterministic forward pass. [Sidon inference source](https://github.com/sarulab-speech/Sidon/blob/b0c5d0ceed571aff3df1583172ab4d357fe9b6de/src/sidon/dialoguesidon2/infer.py)
- The runner interleaves the two native float32 tracks in a 24 kHz float WAV
  to preserve their samples for enrollment matching and evaluation. It writes
  the shared matcher log beside the WAV and reuses pairs with both files
  present. The inference hash includes the installed Sidon package version,
  the Hub snapshot revision or local release file digests, backend settings,
  and enrollment matching settings. [Runner](../../scripts/baselines/dialoguesidon2.py) ·
  [Enrollment matcher](../../scripts/baselines/enrollment_matching.py)

**Setup and invocation**

Run the setup script from the RTSS root. It defaults to
`output/baselines/dialoguesidon2` and accepts an alternate install directory.
It uses Python 3.12, PyTorch and TorchAudio 2.8 with CUDA 12.8, and FFmpeg for
audio decoding. Sidon's relative-key attention uses the Transformers 4 API.
Pip installs Sidon from a temporary checkout of the commit pinned in the script.
[Setup script](../../scripts/baselines/dialoguesidon2_setup.sh)

```bash
bash scripts/baselines/dialoguesidon2_setup.sh
```

Follow the common smoke test to copy the input pair and select a GPU.
`--model_path` defaults to `sarulab-speech/DialogueSidon2` and accepts a
Hugging Face Hub model ID or a local release directory containing
`config.json` and `model.safetensors`. Hub releases and the shared WeSpeaker
model are cached on first use. [DialogueSidon2 release](https://huggingface.co/sarulab-speech/DialogueSidon2) ·
[WeSpeaker cache](../../README.md#model-cache-and-selection)

```bash
conda run --no-capture-output --prefix output/baselines/dialoguesidon2/env \
    python scripts/baselines/dialoguesidon2.py \
    --input_dir /path/to/temporary/inputs \
    --input_filter CallFriend_eng_n/6952/target_channel_0/29.wav \
    --overwrite
```

**Verification**

- The fresh environment passed `pip check` with Sidon 0.1.0 at
  `b0c5d0ceed571aff3df1583172ab4d357fe9b6de`, Python 3.12.16, PyTorch and
  TorchAudio 2.8.0+cu128, Transformers 4.57.6, TorchCodec 0.7.0, FFmpeg
  7.1.1, and CPU ONNX Runtime 1.26.0. The official release resolved to Hub
  revision `aeb57646f869d7a10337e9790c8819834bf8bd8a`. Local release resolution
  recorded SHA-256 digests for the config and weights.
- The copied 60-second CallFriend mixture ran on an H200. It produced
  `29_separated_b35203e1.wav` with two channels and exactly 1,440,000 frames
  at 24 kHz. The root record used `upstream_version` `0.1.0` and recomputed to
  hash `b35203e1`. The matching log showed native left at `0.2123726` and native
  right at `0.5035160`, with a swap.
  A separate upstream run confirmed native windows starting at 0, 25, and
  30 seconds and verified both saved channels sample for sample in swapped order.
  A case-insensitive selection reused both files with the Hub offline and
  CUDA hidden. An empty selection exited successfully before model loading.
- Ruff lint and format checks passed. Pytest reported 296 passed and 11 skipped.

### Stage 4 — Add Kezek

- Add `kezek.py` around the upstream Kezek model on CUDA. Load the model
  once and reuse it for every mixture that needs inference. Use the CLI's
  audio loader and normalization and pass the whole waveform to the model
  so it handles the input length and its 8-second windows with 2-second
  overlap. Combine the native A/B tracks and apply the shared matcher.
  [Kezek CLI](https://raw.githubusercontent.com/Manifestro/kezek/main/kezek/cli.py) ·
  [Kezek pipeline](https://raw.githubusercontent.com/Manifestro/kezek/main/kezek/pipeline.py)
- In a fresh Kezek environment, run the common smoke test on the full
  60-second mixture. Verify that the output includes all samples across
  multiple windows and that the enrollment matching log agrees with the
  channel order.

**Implementation notes**

- The runner loads Kezek on the first visible CUDA device when a pair first
  needs inference. It uses `kezek.cli.read16k` to downmix and resample, then
  applies and reverses the CLI's peak normalization around the model call.
  Kezek handles windowing and crossfades. The runner logs the upstream speech
  and overlap durations, writes the two tracks directly as one stereo PCM16
  WAV, and applies the shared matcher. Pair failures are reported individually.
  [Runner](../../scripts/baselines/kezek.py) · [Enrollment matcher](../../scripts/baselines/enrollment_matching.py)
- The runner uses the official `manifestro/kezek-v1` checkpoint and the
  upstream inference defaults, including the internal spectral initializer
  seed of zero. The runner passes the resolved Hub revision to
  `Kezek.from_pretrained` so the loaded weights match the recorded revision.
  The inference hash records the installed Kezek version, model snapshot
  revision, backend and inference settings, and enrollment matching settings.
  [Kezek weights](https://huggingface.co/manifestro/kezek-v1) · [Kezek source](https://github.com/Manifestro/kezek/tree/e6af6cf4b3b8c97517e22f988df9d3965755186d)

**Setup and invocation**

Run the setup script from the RTSS root. It defaults to
`output/baselines/kezek` and accepts an alternate install directory. It uses
Python 3.12 and CUDA 12.8 builds of PyTorch and TorchAudio. Pip installs
Kezek from a temporary checkout of `e6af6cf4b3b8c97517e22f988df9d3965755186d`.
[Setup script](../../scripts/baselines/kezek_setup.sh)

```bash
bash scripts/baselines/kezek_setup.sh
```

Follow the common smoke test to copy the input pair and select a CUDA GPU
with bfloat16 support. The first run caches the Kezek checkpoint and the
shared WeSpeaker model. A run reuses a pair when its WAV and enrollment
matching log both exist. Use `--overwrite` to regenerate the pair.
[WeSpeaker cache](../../README.md#model-cache-and-selection)

```bash
conda run --no-capture-output --prefix output/baselines/kezek/env \
    python scripts/baselines/kezek.py \
    --input_dir /path/to/temporary/inputs \
    --input_filter CallFriend_eng_n/6952/target_channel_0/29.wav \
    --overwrite
```

**Verification**

- A fresh installation passed `pip check` with Python 3.12.16, Kezek 1.0.1,
  PyTorch and TorchAudio 2.11.0+cu128, Hugging Face Hub 2.5.0, and CPU ONNX
  Runtime 1.32.0. The first run populated an empty Hub cache with model
  revision `04bfc5738c53505bb155debefaac08695c6f0bce` and used the existing
  verified WeSpeaker cache.
- On an H200, the copied 60-second CallFriend mixture produced
  `29_separated_898afcf9.wav` with two PCM16 channels and 960,000 frames per
  channel at 16 kHz. Both channels matched a separate upstream CLI run sample
  for sample. The enrollment log recorded original A at `0.4903993` and B
  at `0.7580320`, so B was saved on the left. The root args record recomputed
  to the same hash, and the input tree contained only the final output and
  matching log alongside the original pair and args record.
- A case-insensitive selection reused the outputs with the Hub offline and
  CUDA hidden. An offline overwrite regenerated the same hash and a
  byte-identical WAV. An empty selection succeeded in the development
  environment without loading Kezek. Ruff lint and format checks passed,
  and pytest reported 296 passed and 11 skipped.
- The direct-call runner loaded the model once for two copies of the
  60-second sample in separate subdirectories. Both WAVs and matching logs
  were byte-identical to the CLI-based runner's output under hash
  `898afcf9`. Both pairs were reused with the Hub offline and CUDA hidden.

### Stage 5 — Add both WeSep Real-TSE checkpoints

- First resolve the environment conflict. Upstream documents Python 3.10 and
  pins NumPy 1.22.4, librosa 0.10.1, and tqdm 4.64.0 below RTSS's minimums.
  Try the official clone and its inference dependencies on Python 3.12 with
  mutually compatible versions. Verify dependency resolution with
  `python -m pip check` and smoke-test the upstream entry point. Record
  any necessary changes from the upstream setup in the install instructions.
  If a required dependency still prevents a compatible install, record the
  exact conflict before proposing a packaging change.
  [Upstream setup](https://github.com/REAL-TSE/wesep-real-tse#1-clone--install) ·
  [Upstream requirements](https://raw.githubusercontent.com/REAL-TSE/wesep-real-tse/main/requirements.txt) ·
  [RTSS package requirements](../../pyproject.toml)
- Add `wesep_real_tse.py` with an explicit checkpoint choice for
  `tfmap_context_100` and `tfmap_context_causal_100`. Load the upstream
  extractor on CUDA with the settings from `evaluate.py` and reuse the
  model across mixture/enrollment pairs. Validate that each mixture is at most
  60 seconds and save the native mono target directly.
  [Upstream inference script](https://raw.githubusercontent.com/REAL-TSE/wesep-real-tse/main/evaluate.py)
- Run the common smoke test for both checkpoints in the fresh WeSep environment.
  Confirm that a 60-second input works for each, that each writes a single
  channel under a distinct hash, and that a longer input fails before
  inference. Confirm the output rate against the checkpoint and inference
  settings.

**Implementation notes**

- The runner requires `--checkpoint` for either the non-causal
  `tfmap_context_100` or the causal `tfmap_context_causal_100`. It checks the
  mixture's frame count against the 60-second limit at its original sample
  rate. The first valid pair that needs inference loads the model on CUDA
  through `wesep.load_model_local`. Each pair uses `extract_speech` with
  the upstream waveform and output normalization and writes the mono target
  at 16 kHz. An existing WAV is reused unless `--overwrite` is set.
  [Runner](../../scripts/baselines/wesep_real_tse.py)
- Upstream enrollment VAD uses Silero to detect speech in the enrollment,
  concatenates the detected speech segments, and skips extraction if it
  finds none. The flag applies only to enrollment. The baseline keeps
  VAD disabled and uses the full enrollment.
  [Upstream extractor](https://github.com/REAL-TSE/wesep-real-tse/blob/d9ed77d788e9bc8ca08d15854defe404e4593773/wesep/cli/extractor.py)
- The inference hash includes the checkpoint name, SHA-256 digests of
  `avg_model.pt` and `config.yaml`, installed WeSep and backend versions, and
  the inference settings. The source revision is pinned in the setup script.
  The runner applies `--seed` before every extraction, including the first,
  because the enrollment filterbank uses random dither. The seed defaults
  to 42 and accepts unsigned 32-bit integers, the range supported by NumPy
  in WeSep's seed helper.
  [Upstream inference source](https://github.com/REAL-TSE/wesep-real-tse/blob/d9ed77d788e9bc8ca08d15854defe404e4593773/evaluate.py)

**Setup and invocation**

Run the setup from the RTSS root. It defaults to
`output/baselines/wesep_real_tse` and accepts an alternate install directory.
It clones WeSep at `d9ed77d788e9bc8ca08d15854defe404e4593773` and installs
WeSpeaker at `8f53b6485d9f88a207bd17e7f8dba899495ec794` as upstream specifies.
The setup uses Python 3.12, CUDA 12.8 builds of PyTorch and TorchAudio, and the
RTSS core package. The TorchAudio range keeps both its native file loader and
the backend API used by S3PRL. The setup installs PyYAML and the packages
WeSpeaker imports at startup, including ONNX Runtime, S3PRL, OpenAI Whisper
and PEFT. The Whisper frontend imports `openai-whisper` under the name
`whisper`. These checkpoint runs use their bundled speaker encoder. Installing
the inference dependencies directly lets pip resolve NumPy, librosa, and tqdm
against the RTSS minimums. WeSpeaker's dependency on `hdbscan` 0.8.37 required
a C compiler for its Python 3.12 wheel build.
[Setup script](../../scripts/baselines/wesep_real_tse_setup.sh)

```bash
bash scripts/baselines/wesep_real_tse_setup.sh
```

Download the official checkpoint archive and extract the two `tfmap_context_*`
directories into `output/baselines/wesep_real_tse/pretrained/`. Each directory
contains `avg_model.pt` and `config.yaml`. The default model location is the
`pretrained` directory beside the upstream clone. Use `--upstream_dir` for a
clone at a custom location and `--pretrained_dir` if the checkpoints are
stored elsewhere. The runner imports WeSep from the clone, which contains
model modules omitted by the upstream wheel.
[Official checkpoint download](https://github.com/REAL-TSE/wesep-real-tse#2-download-pretrained-model)

After copying the sample into a temporary input tree and selecting a GPU as
described in the common smoke test, run both variants separately.

```bash
for checkpoint in tfmap_context_100 tfmap_context_causal_100; do
    conda run --no-capture-output --prefix output/baselines/wesep_real_tse/env \
        python scripts/baselines/wesep_real_tse.py \
        --input_dir /path/to/temporary/inputs \
        --input_filter CallFriend_eng_n/6952/target_channel_0/29.wav \
        --checkpoint "$checkpoint" --seed 42 --overwrite
done
```

**Verification**

- The Python 3.12.16 environment passed `pip check` and the upstream
  `evaluate.py --help` check. It resolved WeSep and WeSpeaker to package
  version `0.0.0`, PyTorch and TorchAudio to `2.8.0+cu128`, NumPy to
  `1.26.4`, librosa to `0.11.0`, and tqdm to `4.70.1`. WeSpeaker's
  additional imports used ONNX Runtime `1.32.0`, S3PRL `0.4.18`, OpenAI
  Whisper `20250625`, and PEFT `0.22.0`.
- On an H200, both checkpoints processed the full 60-second CallFriend sample
  and wrote mono PCM16 WAVs with 960,000 frames at 16 kHz. Both checkpoint
  configs and the explicit 16 kHz extractor setting agreed with the WAV headers.
  The non-causal hash was `6cdd2c50` and the causal hash was `ec2c9b5e`.
  Each root args record recomputed to its output hash and matched the
  checkpoint file digests. The direct runner loaded each checkpoint once
  for two copies of the sample. All four WAVs were byte-identical to their
  corresponding single-pair upstream CLI outputs.
- Omitting `--seed` reused the existing seed-42 output. Running the non-causal
  checkpoint with seed `4294967295` wrote two byte-identical copies under a
  distinct hash. The CLI rejected values outside the supported seed range.
- Both variants rejected a mixture of 480,001 frames at 8 kHz before
  loading a model. Case-insensitive filtering reused both WAVs with
  CUDA hidden. A second clean setup at a custom install path reused the
  non-causal WAV using `--upstream_dir` and `--pretrained_dir`. An empty
  selection succeeded before checking the upstream path. Ruff lint and
  format passed, and pytest reported 296 passed and 11 skipped.

### Stage 6 — Verify evaluator compatibility and document the workflow

- Add a README link to baseline setup and usage in this plan. Keep tested
  install and invocation commands, checkpoint selection, output naming, and
  enrollment matching details in the relevant stage notes.
- Copy the example's reference and an existing RTSS separation into the
  temporary tree for integration. Run `rtss.eval --metrics core` with the same
  filter and verify that RTSS and the baseline configurations produce distinct
  reports. Verify that file discovery skips enrollment matching logs and that
  evaluation marks mono results as target-only.
- Re-run one baseline with the same arguments to verify reuse, then with
  `--overwrite` to verify regeneration under the same hash. Confirm that a
  different selection only changes which inputs are processed.
- Run the existing Ruff lint, Ruff format, and pytest checks in the `audio`
  environment for the shared utility changes. Use the clean-environment smoke
  runs as the checks for baseline setup and inference.

## Common smoke test

1. Copy `29.wav` and `29_enrollment.wav` from
   `output/eval/dataset_magicodec_131k_60s_dev_metadata/CallFriend_eng_n/6952/target_channel_0/`
   into a matching nested path in a temporary input tree. The source mixture
   has 480,000 frames at 8 kHz, giving exactly 60 seconds.
2. Before each GPU run, inspect `nvidia-smi` and use `CUDA_VISIBLE_DEVICES`
   to expose the least-used compatible GPU. Run the baseline script with
   `--input_dir` pointing at the temporary root,
   `--input_filter CallFriend_eng_n/6952/target_channel_0/29.wav`, and
   `--overwrite`. Verify each script in its own clean environment and log both
   WeSep checkpoint runs. [Repository checks and GPU etiquette](../../AGENTS.md)
3. Read the output WAV's channel count, frame count, and rate. Compute expected
   frames per channel as `input_frames * native_output_rate / input_rate`.
   Expect exactly 1,440,000 frames for the 24 kHz baselines and 960,000 for
   the 16 kHz baselines. Check two channels for FastDialogueSidon, DialogueSidon2,
   and Kezek, and one for each WeSep checkpoint. Inspect the root args record
   and confirm the hash matches the output names.
