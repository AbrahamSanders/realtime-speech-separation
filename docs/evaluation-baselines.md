# Evaluation Baselines

This document specifies the baseline speech separation models to be used in comparative evaluation against our RTSS model.

## Common Requirements

### Setup and Inference

Each baseline model should be cloned from its official repository and set up according to its respective instructions in a fresh Python environment.
Install the core `realtime-speech-separation` package without extras. No unit tests of baseline system setup or inference are needed.

A script to run inference using the baseline on the mixture + enrollment pairs under an input directory shall go into the `scripts/baselines` directory.
Provide a companion `<baseline>_setup.sh` in the same directory. It must create
a dedicated Conda environment, clone the official repository, install the
baseline dependencies and the core RTSS package, and show how to run inference
in that environment.

For example, run `bash scripts/baselines/fastdialoguesidon_setup.sh` and use the
environment it creates to run FastDialogueSidon on the evaluation pairs.

```bash
python scripts/baselines/fastdialoguesidon.py \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --seed=42
```

This will recurse through all subdirectories of --input_dir and process all mixture + enrollment pairs found within, 
generating the corresponding separated output in place just as `rtss.separate` does. Similar to `rtss.separate`, the inference arguments
should be hashed and saved in the root of the input directory. Each separated output shall have the corresponding hash appended to its filename.
The hash uniquely identifies the inference conditions, capturing the used separator model and its inference arguments.

```text
input_dir/
├── dataset_a/
│   ├── 1.wav
│   ├── 1_enrollment.wav
│   ├── 1_separated_dcaf4f46.wav <-- separated output from rtss.separate
│   ├── 1_separated_h54j6j35.wav <-- separated output from the baseline
├── dataset_b/
│   ├── 2.wav
│   ├── 2_enrollment.wav
│   ├── 2_separated_dcaf4f46.wav <-- separated output from rtss.separate
│   ├── 2_separated_h54j6j35.wav <-- separated output from the baseline
├── args_dcaf4f46.json <-- inference arguments for rtss.separate
└── args_h54j6j35.json <-- inference arguments for the baseline
```

The Evaluation CLI [rtss.evaluate](../README.md#evaluation-cli) already uses the inference hash to independently
evaluate and summarize the performance of each separated output, ensuring that results are correctly attributed to 
the corresponding inference conditions.

### Target Speaker Enrollment

Unlike RTSS, some baselines are not true Target Speaker Extraction (TSE) models, meaning they do not accept an enrollment audio or 
speaker embedding to guide the separation process. Instead, they arbitrarily assign a speaker to the left or right channel 
in the output duplex audio. To use such a baseline in a comparative TSE evaluation, we need to implement a speaker assignment 
strategy to consistently map the separated channels to the target speaker.

To achieve this without a reference separation, we can embed the target speaker's enrollment audio into a speaker embedding 
and then compare it with the embeddings of the separated channels to determine which channel corresponds to the target speaker.
The channel with the highest cosine similarity to the target speaker embedding would be assigned as the target speaker (left) channel.

Record the cosine similarities in a JSON enrollment matching log beside the separated WAV.

```text
input_dir/
├── dataset_a/
│   ├── 1.wav
│   ├── 1_enrollment.wav
│   ├── 1_separated_h54j6j35.wav <-- separated output from the baseline
│   ├── 1_separated_h54j6j35_enroll_matching.json <-- JSON file containing cosine similarities used for enrollment matching
```

### GPU Inference

All baseline scripts should load the models onto the default CUDA device and do GPU inference. Baselines that provide their own native
pipelines most likely already do this.

### Code Resuse

When implementing baseline scripts, reuse the portion of the `rtss.separate` inference CLI that handles audio pair discovery and argument hashing.
Do not call or modify the `rtss.separate` code itself. This utility code lives in [cli_utils.py](../src/realtime_speech_separation/utils/cli_utils.py)
and [data_utils.py](../src/realtime_speech_separation/utils/data_utils.py).

Allow the baseline pipelines to handle audio loading/saving, preprocessing, and model inference.

For baselines that require post-hoc enrollment matching of arbitrarily-assigned channels, implement and share a single reusable function that takes the
output audio path, reads it, flips the channels if necessary, and writes the corrected audio back to the same path along with its enrollment matching log.

### Verification

No pytest unit tests should be built for the baseline scripts or the setup of their respective pipelines.
Verify each baseline script by independently spinning up the clean environment, installing the pipeline, and running the script
on a sample mixture + enrollment pair from `output/eval/dataset_magicodec_131k_60s_dev_metadata/CallFriend_eng_n`. Verification must
check that the output audio is saved and it contains the expected number of channels and samples. Each baseline has a native sample rate,
so the expected number of samples must be calculated based on the native sample rate of the baseline model and the duration of the input audio segment.
The expected number of channels depends on the baseline. If it supports duplex output, the expected number of channels is 2. Otherwise, for traditional
TSE baselines, the expected number of channels is 1 (the target channel).

## Baseline Models

### FastDialogueSidon

FastDialogueSidon is a speech separation model designed for converting mono conversational audio into duplex, single-speaker-per-channel audio.
It is based on the original [DialogueSidon](https://arxiv.org/abs/2604.09344) model, with optimizations for faster inference.

FastDialogueSidon does not natively accept target speaker enrollment.

Use the Triton implementation of [FastDialogueSidon](https://github.com/higurashi-ai/FastDialogueSidon#quick-start) for inference.

The repo provides a reference CLI tool [here](https://github.com/higurashi-ai/FastDialogueSidon/blob/main/triton/scripts/run.py) showing how
to run inference using the Triton implementation of FastDialogueSidon.

FastDialogueSidon allows up to 120s of audio to be processed in a single inference pass, and expects callers to chunk longer audio
prior to inference. For our purpose we already chunk audio to to 60s segments, so the baseline script must only validate that no
input is longer than 120s. FastDialogueSidon's pipeline takes care of resampling the input audio to its native sample rate if necessary.

The huggingface model can be found [here](https://huggingface.co/higurashi-ai/FastDialogueSidon) with weights and more usage examples.

### DialogueSidon2

DialogueSidon2 is an improved version of the original [DialogueSidon](https://arxiv.org/abs/2604.09344) model, trained on more 
data and eliminating the diffusion head and sampling steps.

DialogueSidon2 does not natively accept target speaker enrollment.

Use the implementation of [DialogueSidon2](https://github.com/sarulab-speech/Sidon/#inference-1) for inference.

The repo provides a reference CLI tool `python -m sidon.dialoguesidon2.infer` for running inference with DialogueSidon2.

DialogueSidon2 allows up to 30s of audio to be processed in a single inference pass, and automatically handles longer inputs
by chunking the input into 30s segments with 5s of overlap. The separated segments are independently processed and later concatenated 
with crossfade to form the final output. Thus no input length validation is needed. DialogueSidon2's pipeline also takes care of resampling 
the input audio to its native sample rate if necessary.

The huggingface model can be found [here](https://huggingface.co/sarulab-speech/DialogueSidon2) with weights and more usage examples.

### Kezek

[Kezek](https://arxiv.org/abs/2611.16933) is a speech separation model similar to DialogueSidon.

Kezek does not natively accept target speaker enrollment.

Use the implementation of [Kezek](https://github.com/Manifestro/kezek#use) for inference.

The repo provides a reference CLI tool `kezek-separate` for running inference with Kezek.

Kezek allows up to 8s of audio to be processed in a single inference pass, and automatically handles longer inputs
by chunking the input into 8s segments with 2s of overlap. The separated segments are independently processed and later concatenated 
with crossfade to form the final output. Thus no input length validation is needed. Kezek's pipeline also takes care of resampling 
the input audio to its native sample rate if necessary.

The huggingface model can be found [here](https://huggingface.co/manifestro/kezek-v1) with weights and more usage examples.

### WeSep Real-TSE (SLT 2026 Real-TSE Challenge Baseline)

[WeSep Real-TSE](https://github.com/REAL-TSE/wesep-real-tse) toolkit provides baseline models for target speaker extraction 
used by the [SLT 2026 Real-TSE Challenge](https://arxiv.org/pdf/2607.15198).

The baseline models are causal and non-causal BSRNN models that accept a target speaker enrollment and output a single target speaker channel.

Use the extractor and settings from the [upstream inference script](https://github.com/REAL-TSE/wesep-real-tse#3-run-inference) with the `tfmap_context_100` (non-causal) and `tfmap_context_causal_100` (causal) checkpoints.

The maximum input length is not clearly documented, and the implementation code does not appear to use any chunking or overlap strategy for longer inputs. 
The [Challenge Evaluation Dataset](https://huggingface.co/datasets/REAL-TSE/REAL-T) reports mean mixture lengths of around 18 seconds. It is likely
that the model will be able to handle our 60s evaluation chunks without issues, and we should only validate that inputs are no longer than 60 seconds.
