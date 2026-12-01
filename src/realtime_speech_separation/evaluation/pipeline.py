"""Evaluate selected triples with shared resources and mixture-local reuse."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Self

from .asr import DEFAULT_ASR_MODEL_NAME, AsrBackendError, WhisperAsr
from .audio import MIN_RECORDING_SECONDS, AudioTriple, load_audio_triple
from .metrics import DnsmosP808, MetricScore, Pesq, SiSdr, SpeakerCosine, Stoi, Ter, Visqol, centered_zero_energy
from .reporting import compatible_result, content_digest, evaluation_identity, result_path, write_result
from .speaker import MODEL_NAME, ReferencePrototype, WeSpeaker
from .types import (
    ALL_METRICS,
    IMPROVEMENT_METRICS,
    INTERVAL_METRICS,
    ActivityResult,
    AudioSource,
    AudioSources,
    Channel,
    ChannelResult,
    EvaluationConfig,
    Interval,
    IntervalMetricResult,
    IntervalSource,
    Metric,
    MetricResult,
    RecordingError,
    RecordingResult,
    SpeechRegion,
    TokenErrorResult,
    Transcript,
)
from .vad import (
    ACTIVITY_FRAME_SAMPLES,
    MERGE_GAP_SAMPLES,
    OVERLAP_MIN_ACTIVE_SAMPLES,
    OVERLAP_MIN_SPAN_SAMPLES,
    UTTERANCE_MIN_ACTIVE_SAMPLES,
    SileroVad,
    SpeechDetector,
    prepare_reference,
    prepare_separation,
)

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)
_PIPELINE_SLOT = Lock()
CORE_METRICS: tuple[Metric, ...] = ("si_sdri", "overlap_si_sdri", "activity", "stoi", "stoii")
METRIC_FAMILIES = {
    "si_sdri": "si_sdr",
    "overlap_si_sdri": "si_sdr",
    "stoi": "stoi",
    "stoii": "stoi",
    "pesq": "pesq",
    "visqol": "visqol",
    "dnsmos_p808": "dnsmos_p808",
    "speaker_cosine": "speaker_cosine",
}
IntervalAdapter = SiSdr | Stoi | Pesq | Visqol | DnsmosP808 | SpeakerCosine


class EvaluationUnavailableError(RuntimeError):
    """The evaluation pipeline cannot start or process the requested input."""


def _cuda_device() -> torch.device:
    """Resolve the first visible CUDA device and report an unavailable PyTorch runtime."""
    error = (
        "--gpu requires CUDA-enabled PyTorch and a visible NVIDIA GPU. "
        "Install a CUDA build of PyTorch and check the NVIDIA driver and CUDA_VISIBLE_DEVICES."
    )
    try:
        import torch

        available = torch.cuda.is_available()
    except (ImportError, OSError, RuntimeError) as exc:
        raise EvaluationUnavailableError(f"{error} {exc}") from exc
    if not available:
        raise EvaluationUnavailableError(error)
    return torch.device("cuda:0")


def _resolve_metrics(names: Sequence[str]) -> tuple[Metric, ...]:
    """Expand all/core and reject unknown or empty selections."""
    selected = set()
    for name in names:
        if name == "all":
            selected.update(ALL_METRICS)
        elif name == "core":
            selected.update(CORE_METRICS)
        elif name in ALL_METRICS:
            selected.add(name)
        else:
            raise EvaluationUnavailableError(f"Unknown metric: {name}")
    if not selected:
        raise EvaluationUnavailableError("Select at least one metric")
    return tuple(sorted(selected))


def _interval_result(
    interval: Interval, source: IntervalSource, output: MetricScore, baseline: MetricScore | None = None
) -> IntervalMetricResult:
    """Retain available paired components even when an improvement is undefined."""
    if baseline is None:
        return IntervalMetricResult(interval, source, output.status, output.value, output.reason)
    input_score, output_score = baseline.value, output.value
    if output.status == baseline.status == "scored":
        difference = output_score - input_score
        return IntervalMetricResult(
            interval, source, "scored", difference, input_score=input_score, output_score=output_score
        )
    if output.status == "ineligible":
        status, reason = output.status, output.reason
    elif output.status == "failed" or baseline.status == "failed":
        status = "failed"
        reason = output.reason if output.status == "failed" else f"baseline_{baseline.reason}"
    elif output.status != "scored":
        status, reason = output.status, output.reason
    else:
        status, reason = "undefined", f"baseline_{baseline.reason}"
    return IntervalMetricResult(
        interval, source, status, reason=reason, input_score=input_score, output_score=output_score
    )


class EvaluationPipeline:
    """Sequential per-mixture evaluation with injectable VAD, metric, speaker, and ASR adapters.

    Each call scopes reference timing, prototypes, transcripts, and baseline caches to one
    mixture. Failed results are persisted for diagnosis and recomputed later.
    """

    def __new__(cls) -> Self:
        """Require construction through the factory that claims the pipeline slot."""
        raise TypeError("Use EvaluationPipeline.create() to construct an evaluation pipeline.")

    @classmethod
    def create(
        cls,
        input_dir: Path,
        metrics: Sequence[str],
        *,
        gpu: bool = False,
        speaker_model_path: Path | None = None,
        asr_model_name: str = DEFAULT_ASR_MODEL_NAME,
        asr_language: str | None = None,
    ) -> Self:
        """Create the process's sole pipeline and allow retries after failed preflight."""
        if not _PIPELINE_SLOT.acquire(blocking=False):
            raise EvaluationUnavailableError(
                "Only one evaluation pipeline can be created per process. "
                "Start another rtss.eval process with a different --input_filter."
            )
        try:
            pipeline = object.__new__(cls)
            pipeline._initialize(input_dir, metrics, gpu, speaker_model_path, asr_model_name, asr_language)
        except BaseException:
            _PIPELINE_SLOT.release()
            raise
        return pipeline

    def _initialize(
        self,
        input_dir: Path,
        metrics: Sequence[str],
        gpu: bool,
        speaker_model_path: Path | None,
        asr_model_name: str,
        asr_language: str | None,
    ) -> None:
        """Resolve the device and preflight selected adapters and model assets before processing."""
        metrics = _resolve_metrics(metrics)
        device: str | torch.device = "cpu"
        if gpu:
            device = _cuda_device()
            if "ter" in metrics:
                raise EvaluationUnavailableError(
                    "CUDA support is pending for ter. Use CPU mode for TER or select metrics that omit ter."
                )
        adapters: dict[str, IntervalAdapter] = {}
        speaker_extractor = None
        asr_adapter = None
        ter_adapter = None
        # Import and initialize only requested metric families, before any output writes.
        try:
            if "ter" in metrics:
                asr_adapter = WhisperAsr(asr_model_name, asr_language)
                ter_adapter = Ter()
            if "speaker_cosine" in metrics:
                speaker_extractor = WeSpeaker(speaker_model_path, device=device)
                adapters["speaker_cosine"] = SpeakerCosine(speaker_extractor)
            families = {METRIC_FAMILIES[name] for name in metrics if name in METRIC_FAMILIES}
            factories = {
                "si_sdr": partial(SiSdr, device=device),
                "stoi": Stoi,
                "pesq": Pesq,
                "visqol": Visqol,
                "dnsmos_p808": partial(DnsmosP808, device=device),
            }
            for family in sorted(families - adapters.keys()):
                adapter = factories[family]()
                if "min_active_samples" not in getattr(adapter, "parameters", {}):
                    raise RuntimeError(f"{family} adapter must declare min_active_samples")
                adapters[family] = adapter
            detector = SileroVad(device=device)
        except (ImportError, OSError, RuntimeError) as exc:
            raise EvaluationUnavailableError(f"Evaluation backend preflight failed: {exc}") from exc
        versions = {"numpy": version("numpy"), "librosa": version("librosa"), "soundfile": version("soundfile")}
        versions["torch"] = str(detector.torch_version)
        for adapter in adapters.values():
            versions.update(adapter.versions)
        model_digests = {"silero_vad.jit": detector.model_digest}
        if "visqol" in adapters:
            model_digests["visqol_speech.tflite"] = adapters["visqol"].model_digest
        if "dnsmos_p808" in adapters:
            model_digests.update(adapters["dnsmos_p808"].model_digests)
        parameters = {name: adapter.parameters for name, adapter in adapters.items()}
        if speaker_extractor is not None:
            model_digests[MODEL_NAME] = speaker_extractor.model_digest
        if asr_adapter is not None:
            model_digests[asr_adapter.model_filename] = asr_adapter.model_digest
            parameters["asr"] = asr_adapter.parameters
        if ter_adapter is not None:
            versions.update(ter_adapter.versions)
            parameters["ter"] = ter_adapter.parameters
        configuration = EvaluationConfig(
            metrics=metrics,
            parameters={
                "protocol_scope": "full" if len(metrics) == len(ALL_METRICS) else "partial",
                "vad": detector.parameters,
                "timing": {
                    "min_recording_seconds": MIN_RECORDING_SECONDS,
                    "merge_gap_samples": MERGE_GAP_SAMPLES,
                    "utterance_min_active_samples": UTTERANCE_MIN_ACTIVE_SAMPLES,
                    "overlap_min_active_samples": OVERLAP_MIN_ACTIVE_SAMPLES,
                    "overlap_min_span_samples": OVERLAP_MIN_SPAN_SAMPLES,
                    "activity_frame_samples": ACTIVITY_FRAME_SAMPLES,
                    "activity_majority": "strict_actual_frame_span",
                },
                **parameters,
            },
            metric_backend_versions=versions,
            vad_backend_version=detector.backend_version,
            speaker_backend_version=speaker_extractor.backend_version if speaker_extractor is not None else None,
            asr_backend_version=asr_adapter.backend_version if asr_adapter is not None else None,
            model_digests=model_digests,
        )
        self.input_dir = input_dir
        self.configuration = configuration
        self.evaluation_id = evaluation_identity(configuration)
        self.detector: SpeechDetector = detector
        self.adapters = adapters
        self.speaker_extractor = speaker_extractor
        self.asr_adapter = asr_adapter
        self.ter_adapter = ter_adapter

    def _source(self, path: Path) -> AudioSource:
        """Fingerprint bytes independently of decoding, retaining missing paths."""
        relative = os.path.relpath(path, self.input_dir)
        try:
            digest = content_digest(path)
        except OSError:
            digest = None
        return AudioSource(relative, digest)

    def evaluate_mixture(
        self, mixture: Path, reference: Path, separations: Sequence[tuple[Path, str]], *, overwrite: bool = False
    ) -> tuple[list[RecordingResult], set[str]]:
        """Load/reuse selected results, returning records and reused separation paths."""
        results, cached_paths = [], set()
        if not separations:
            return results, cached_paths
        inference_hashes = [inference_hash for _, inference_hash in separations]
        if len(inference_hashes) != len(set(inference_hashes)):
            raise EvaluationUnavailableError(f"Multiple separated audio files share an inference suffix for {mixture}")
        mixture_source, reference_source = self._source(mixture), self._source(reference)
        reference_speech = None
        baselines = {}
        prototypes: dict[Channel, ReferencePrototype] = {}
        transcripts: dict[Channel, Transcript | str] = {}
        for separated, inference_hash in separations:
            sources = AudioSources(mixture_source, reference_source, self._source(separated))
            destination = result_path(mixture, inference_hash, self.evaluation_id)
            if not overwrite:
                try:
                    payload = destination.read_text(encoding="utf-8")
                except (OSError, UnicodeError):
                    payload = ""
                cached = compatible_result(
                    payload, configuration=self.configuration, inference_hash=inference_hash, sources=sources
                )
                if cached is not None:
                    results.append(cached)
                    cached_paths.add(cached.sources.separated.path)
                    continue

            # Validate the triple once before VAD or scoring and retain native metadata.
            audio = load_audio_triple(mixture, reference, separated)
            if isinstance(audio, RecordingError):
                error = replace(audio, path=os.path.relpath(audio.path, self.input_dir))
                logger.error("Invalid audio %s: %s", error.path, error.reason)
                result = RecordingResult(
                    inference_hash,
                    self.evaluation_id,
                    self.configuration,
                    sources,
                    None,
                    {"T": ChannelResult(), "R": ChannelResult()},
                    status="invalid",
                    error=error,
                )
            else:
                loaded_sources = tuple(
                    replace(
                        source, native_sample_rate=loaded.native_sample_rate, native_channels=loaded.native_channels
                    )
                    for source, loaded in zip(
                        (sources.mixture, sources.reference, sources.separated),
                        (audio.mixture, audio.reference, audio.separated),
                        strict=True,
                    )
                )
                sources = AudioSources(*loaded_sources)
                if reference_speech is None:
                    reference_speech = prepare_reference(audio.reference.samples, self.detector)
                    # Share one reference prototype per channel across this mixture's variants.
                    if self.speaker_extractor is not None:
                        for index, (channel, speech) in enumerate(
                            (("T", reference_speech.target), ("R", reference_speech.residual))
                        ):
                            reference_samples = audio.reference.samples[index]
                            prototypes[channel] = self.speaker_extractor.build_reference_prototype(
                                reference_samples, speech
                            )
                channels = prepare_separation(audio.separated.samples, reference_speech, self.detector)
                vad_failed = False
                for channel, prepared in channels.items():
                    for role in ("reference", "separated"):
                        error = getattr(prepared, f"{role}_vad_error")
                        if error is not None:
                            vad_failed = True
                            logger.error("%s %s VAD failed for %s: %s", role, channel, separated, error)
                for index, channel in enumerate(("T", "R")):
                    scored = self._score_channel_metrics(
                        audio,
                        channel,
                        index,
                        channels[channel],
                        reference_speech.overlap,
                        baselines,
                        prototypes.get(channel),
                    )
                    if self.asr_adapter is not None:
                        scored = self._score_channel_ter(audio, channel, index, scored, transcripts)
                        if scored.ter.status == "failed":
                            logger.error("%s TER failed for %s: %s", channel, separated, scored.ter.reason)
                    channels[channel] = scored
                result = RecordingResult(
                    inference_hash,
                    self.evaluation_id,
                    self.configuration,
                    sources,
                    audio.sample_count,
                    channels,
                    status="failed" if vad_failed else "processed",
                    reference_overlap=reference_speech.overlap,
                )
            write_result(destination, result)
            results.append(result)
        return results, cached_paths

    def _score_channel_ter(
        self,
        audio: AudioTriple,
        channel: Channel,
        index: int,
        prepared: ChannelResult,
        transcripts: dict[Channel, Transcript | str],
    ) -> ChannelResult:
        """Reuse one reference transcript per mixture/channel and one estimate per variant."""
        if prepared.status == "unavailable":
            outcome = TokenErrorResult("unavailable", reason="missing_output_channel")
            return replace(prepared, ter=outcome)
        assert self.asr_adapter is not None and self.ter_adapter is not None
        if channel not in transcripts:
            reference_samples = audio.reference.samples[index]
            try:
                transcripts[channel] = self.asr_adapter.transcribe_reference(reference_samples)
            except AsrBackendError as exc:
                transcripts[channel] = f"reference_{exc}"
        reference = transcripts[channel]
        if isinstance(reference, str):
            outcome = TokenErrorResult("failed", reason=reference)
            return replace(prepared, ter=outcome)

        assert reference.language is not None
        separated_samples = audio.separated.samples[index]
        try:
            separated = self.asr_adapter.transcribe_separated(separated_samples, reference.language)
        except AsrBackendError as exc:
            outcome = TokenErrorResult("failed", reason=f"separated_{exc}")
            return replace(prepared, reference_transcript=reference, ter=outcome)
        outcome = self.ter_adapter(reference, separated)
        return replace(prepared, reference_transcript=reference, separated_transcript=separated, ter=outcome)

    def _score_channel_metrics(
        self,
        audio: AudioTriple,
        channel: Channel,
        index: int,
        prepared: ChannelResult,
        reference_overlap: tuple[SpeechRegion, ...] | None,
        baselines: dict[tuple[str, Channel, Interval], MetricScore],
        prototype: ReferencePrototype | None,
    ) -> ChannelResult:
        """Slice identical bounds without permutation and pool no recording means."""
        metrics = dict(prepared.metrics)
        outputs = {}
        for name in INTERVAL_METRICS:
            if name not in self.configuration.metrics:
                continue
            if prepared.status == "unavailable":
                metrics[name] = MetricResult("unavailable", reason="missing_output_channel")
                continue
            # Obtain the candidate regions and preserve failures of their VAD sources.
            if name in ("dnsmos_p808", "speaker_cosine"):
                if prepared.separated_vad_error is not None:
                    metrics[name] = MetricResult("failed", reason="separated_vad_error")
                    continue
                regions, source = prepared.separated_utterances, "separated_utterance"
            elif name == "overlap_si_sdri":
                if reference_overlap is None:
                    metrics[name] = MetricResult("failed", reason="reference_overlap_vad_error")
                    continue
                regions, source = reference_overlap, "reference_overlap"
            else:
                if prepared.reference_vad_error is not None:
                    metrics[name] = MetricResult("failed", reason="reference_vad_error")
                    continue
                regions, source = prepared.reference_utterances, "reference_utterance"
            family = METRIC_FAMILIES[name]
            adapter = self.adapters[family]
            if isinstance(adapter, SpeakerCosine):
                assert prototype is not None
                if not regions and prototype.outcome.status == "failed":
                    metrics[name] = MetricResult("failed", reason=prototype.outcome.reason)
                    continue
                adapter = adapter.with_prototype(prototype)
            min_active_samples = adapter.parameters["min_active_samples"]
            candidates = []
            for region in regions:
                interval = region.interval
                if region.active_samples < min_active_samples:
                    candidates.append(
                        IntervalMetricResult(interval, source, "ineligible", reason="insufficient_activity")
                    )
                    continue
                key = (family, channel, interval)
                if key not in outputs:
                    output_samples = audio.separated.samples[index, interval.start : interval.end]
                    if adapter.intrusive:
                        reference_samples = audio.reference.samples[index, interval.start : interval.end]
                        outputs[key] = adapter(reference_samples, output_samples)
                    else:
                        outputs[key] = adapter(output_samples)
                baseline = None
                if name in IMPROVEMENT_METRICS:
                    # Share interval baselines across outputs without pooling T and R.
                    if key not in baselines:
                        assert adapter.intrusive
                        reference_samples = audio.reference.samples[index, interval.start : interval.end]
                        mixture_samples = audio.mixture.samples[interval.start : interval.end]
                        baselines[key] = adapter(reference_samples, mixture_samples)
                    baseline = baselines[key]
                candidate = _interval_result(interval, source, outputs[key], baseline)
                candidates.append(candidate)
            metrics[name] = MetricResult("enabled", tuple(candidates))
        # Missing-utterance diagnostics do not depend on separated VAD detection.
        missing = ()
        if prepared.status == "available":
            missing = tuple(
                region.interval
                for region in prepared.reference_utterances
                if centered_zero_energy(audio.separated.samples[index, region.interval.start : region.interval.end])
            )
        activity = prepared.activity if "activity" in self.configuration.metrics else ActivityResult()
        return replace(
            prepared,
            metrics=metrics,
            activity=activity,
            separated_missing_utterances=missing,
            prototype=prototype.outcome if prototype is not None else prepared.prototype,
        )
