# Baseline inference implementation plan

## Objective and scope

Add four entry points under `scripts/baselines/` for FastDialogueSidon,
DialogueSidon2, Kezek, and WeSep Real-TSE. Run each in its own environment with
its official inference pipeline on the default CUDA device. WeSep exposes both
the causal and non-causal checkpoints through one entry point.
[Baseline specification](../evaluation-baselines.md)

Discover mixture and enrollment audio recursively and write a separated WAV next
to each pair. Write one `args_<hash>.json` per inference configuration at the
input root. Duplex outputs place the enrollment-matched target on the left and
write matching scores in a sidecar. WeSep produces a mono target. The existing
`rtss.eval` CLI can then group and evaluate all five configurations alongside
RTSS output. [Evaluation protocol](../evaluation-protocol.md) ·
[Evaluation CLI](../../src/realtime_speech_separation/eval_cli.py)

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
  Keep discovery, run identity, and output handling in a small shared module
  under `src/realtime_speech_separation/`. Leave model loading, preprocessing,
  resampling, chunking, and native audio output to each upstream pipeline.

## Libraries and resources

Clone each official repository outside the input tree and record the upstream
commit, weights revision or digest, and working Python/CUDA setup. Use a fresh
environment per baseline, starting with Python 3.12, and install RTSS with
`python -m pip install -e .` from the RTSS root. Use the upstream runtime
dependencies and install the matching backend only in the duplex environments.
Keep RTSS extras and backend dependencies out of the base package.
[Installation](../../README.md#installation)

| Script | Upstream inference | Expected output |
| --- | --- | --- |
| `fastdialoguesidon.py` | Triton runtime and the FastDialogueSidon weights bundle. [Quick start](https://github.com/higurashi-ai/FastDialogueSidon#quick-start) | Stereo, 24 kHz |
| `dialoguesidon2.py` | `sidon.dialoguesidon2.infer` and the DialogueSidon2 release bundle. [Inference](https://github.com/sarulab-speech/Sidon/#inference-1) | Stereo, 24 kHz |
| `kezek.py` | `kezek-separate` with `manifestro/kezek-v1`. [CLI](https://github.com/Manifestro/kezek#use) | Stereo, 16 kHz |
| `wesep_real_tse.py` | `evaluate.py` with `tfmap_context_100` or `tfmap_context_causal_100`. [Inference](https://github.com/REAL-TSE/wesep-real-tse#3-run-inference) | Mono, 16 kHz with the supplied inference settings |

## Shared inference contract

- Hash the resolved conditions that affect output, including baseline name,
  upstream implementation and model revision or digest, checkpoint or variant,
  backend options, effective seed where used, and the enrollment-matching model
  and settings for duplex runs. Exclude `--input_dir`, `--input_filter`, and
  `--overwrite` from the hash so selections and retries share the same identity.
- Run upstream inference into a temporary location on the output filesystem.
  Where upstream writes two mono files, check equal rates and frame counts
  before interleaving them into a stereo WAV. Keep the native sample rate and
  timing. Final names are `<stem>_separated_<hash>.wav` and, for duplex runs,
  `<stem>_separated_<hash>_enroll_matching.json`.
- After validating the staged WAV and sidecar, serialize publication for the
  same output path. On duplex overwrite, withdraw the old WAV before replacing
  the sidecar. Publish the new WAV last so an interrupted write can be retried.
  By default, skip a completed WAV and, for duplex runs, require its matching
  sidecar before skipping. Rerun incomplete pairs and use `--overwrite` to
  recompute completed ones.
- Report the input path and reason for invalid audio or inference failures, and
  return a nonzero status when any selected pair fails. Keep successful outputs
  available for retry. Use the default visible CUDA device for each separator
  and report setup failures if CUDA is unavailable.

## Implementation stages

Stage 1 establishes the shared runner. Stage 2 adds enrollment matching and the
first duplex pipeline. Stages 3 and 4 reuse that path. Stage 5 depends on
Stage 1 and its environment compatibility check can start there. Stage 6
verifies the combined workflow. Record the actual setup, checks, and deviations
in each stage as it lands.

### Stage 1 — Add discovery and inference provenance

- Add shared input, output, and reuse logic using the contract above. Keep
  each script responsible for its upstream checkpoint arguments and inference
  call. Keep upstream imports and model loading out of discovery and CLI help.
- Keep the eight-character hash format and write the resolved hashed payload
  into `args_<hash>.json` before publishing outputs. Preserve the RTSS
  `llm_model_path` entry through its existing helper.
- In a temporary tree, inspect pair discovery and output paths with nested
  mixtures, companion files, and an orphan mixture. Compare a known RTSS
  argument payload and hash before and after the helper extraction. Confirm a
  changed baseline or checkpoint changes the hash and selection flags leave
  it stable.

### Stage 2 — Add enrollment matching and FastDialogueSidon

- Use the existing multilingual WeSpeaker ONNX model and 16 kHz embedding
  frontend as the proposed common matcher. Reuse its extraction path with
  compatible TorchAudio and CPU ONNX Runtime installed directly in each duplex
  environment. Load one matcher per invocation. Embed the enrollment and each
  complete separated channel. The evaluator's VAD and utterance selection are
  specific to scoring. [WeSpeaker adapter](../../src/realtime_speech_separation/evaluation/speaker.py)
- Implement one path-based matcher that reads the two-channel WAV, computes
  raw cosine scores in original left/right order, and writes the sidecar with
  both scores, the selected original channel, and whether a swap occurred.
  Swap the samples in place on the staged WAV when the right channel wins,
  preserving its rate, frame count, and WAV subtype. Keep the original order
  on exact ties. Record `null` for a silent output channel and use the other
  channel if it has a valid score. Fail the pair for unusable enrollment, no
  valid score, or embedding errors.
- Add `fastdialoguesidon.py` with the upstream Triton loader, inference
  pipeline, and native writer. Validate the original duration at or below
  120 seconds before loading, because the upstream loader can truncate longer
  inputs. Wire `--seed` to the runtime RNG before each selected pair so resumed
  and filtered runs can reproduce the same per-pair seed.
  [Reference runner](https://github.com/higurashi-ai/FastDialogueSidon/blob/main/triton/scripts/run.py) ·
  [Triton runtime](https://raw.githubusercontent.com/higurashi-ai/FastDialogueSidon/main/triton/src/fds_triton/runtime.py)
- In a fresh Triton environment, run the common smoke test with `--seed=42`.
  Inspect both cosine scores and confirm that the selected source track is
  stored on the left. Check that an input just over 120 seconds is rejected
  before the upstream loader runs.

### Stage 3 — Add DialogueSidon2

- Add `dialoguesidon2.py` around the official inference module and confirm
  CUDA placement. Pass the whole mixture through its native resampling,
  30-second windows, 5-second overlap, channel alignment, and crossfades.
  Let the upstream pipeline handle the input length. Combine the two native
  tracks and apply the shared matcher.
  [DialogueSidon2 inference](https://github.com/sarulab-speech/Sidon/#inference-1)
- In a fresh Sidon environment, run the common smoke test on the full
  60-second mixture and verify a single aligned stereo WAV and matching
  sidecar at the expected paths.

### Stage 4 — Add Kezek

- Add `kezek.py` around the upstream `kezek-separate` CLI. Explicitly select
  CUDA. Pass the whole mixture to retain native resampling, normalization,
  and the separator's 8-second windows with 2-second overlap. Combine the
  native A/B tracks and apply the shared matcher. Let the upstream pipeline
  handle the input length and keep its diagnostic JSON in the temporary
  workspace.
  [Kezek CLI](https://raw.githubusercontent.com/Manifestro/kezek/main/kezek/cli.py) ·
  [Kezek pipeline](https://raw.githubusercontent.com/Manifestro/kezek/main/kezek/pipeline.py)
- In a fresh Kezek environment, run the common smoke test on the full
  60-second mixture. Verify that the output includes all samples across
  multiple windows and that the matching sidecar agrees with the channel order.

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
  `tfmap_context_100` and `tfmap_context_causal_100`. Invoke upstream
  `evaluate.py` with `--device cuda`, the mixture and enrollment paths, and
  the staged output path. Validate that the mixture is at most 60 seconds.
  Treat a missing output WAV as a failed pair even if upstream exits
  successfully. Publish the native mono target directly.
  [Upstream inference script](https://raw.githubusercontent.com/REAL-TSE/wesep-real-tse/main/evaluate.py)
- Run the common smoke test for both checkpoints in the fresh WeSep environment.
  Confirm that a 60-second input works for each, that each writes a single
  channel under a distinct hash, and that a longer input fails before
  inference. Confirm the output rate against the checkpoint and inference
  settings.

### Stage 6 — Verify evaluator compatibility and document the workflow

- Add a README link to baseline setup and usage. Document tested install and
  invocation commands per environment, checkpoint selection, output naming,
  and enrollment matching in the baseline documentation.
- Copy the example's reference and an existing RTSS separation into the
  temporary tree for integration. Run `rtss.eval --metrics core` with the same
  filter and verify that RTSS and the baseline configurations produce distinct
  reports, with the duplex sidecars excluded from file discovery and mono
  results marked target-only.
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
