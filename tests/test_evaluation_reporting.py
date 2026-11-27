"""Offline reporting contracts using hand-built counts and interval results."""

import csv
import json
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

import pytest

from realtime_speech_separation import __version__
from realtime_speech_separation.evaluation.reporting import (
    compatible_result,
    content_digest,
    coverage,
    distribution,
    evaluation_identity,
    group_results,
    parse_result,
    selection_identity,
    strict_json_dumps,
    summarize_results,
    write_reports,
    write_result,
)
from realtime_speech_separation.evaluation.types import (
    INTERVAL_METRICS,
    ActivityCounts,
    ActivityResult,
    AudioSource,
    AudioSources,
    ChannelResult,
    EvaluationConfig,
    Interval,
    IntervalMetricResult,
    MetricResult,
    RecordingError,
    RecordingResult,
    ReferenceEmbeddingExtractionResult,
    ReferencePrototypeExtractionResult,
    SpeechRegion,
    TokenCounts,
    TokenErrorResult,
    Transcript,
)


def channel_result(
    configuration: EvaluationConfig,
    *,
    metrics: dict[str, tuple[IntervalMetricResult, ...]] | None = None,
    available: bool = True,
    activity: ActivityResult | None = None,
    ter: TokenErrorResult | None = None,
    prototype: ReferencePrototypeExtractionResult | None = None,
    **kwargs,
) -> ChannelResult:
    """Build explicit disabled/unavailable statuses around each test's measurements."""
    outcomes = {name: MetricResult() for name in INTERVAL_METRICS}
    for name in INTERVAL_METRICS:
        if name in configuration.metrics:
            outcomes[name] = (
                MetricResult("enabled", (metrics or {}).get(name, ()))
                if available
                else MetricResult("unavailable", reason="missing_output_channel")
            )
    if ter is not None and ter.counts is not None:
        kwargs.setdefault("reference_transcript", Transcript("Reference!", "reference", ter.counts.language))
        kwargs.setdefault("separated_transcript", Transcript("Estimate", "estimate", ter.counts.language))
    return ChannelResult(
        status="available" if available else "unavailable",
        metrics=outcomes,
        activity=activity or ActivityResult(),
        ter=ter or TokenErrorResult(),
        prototype=prototype or ReferencePrototypeExtractionResult(),
        **kwargs,
    )


def recording(
    name: str = "a",
    *,
    configuration: EvaluationConfig | None = None,
    target: ChannelResult | None = None,
    residual: ChannelResult | None = None,
    target_only: bool = False,
    sample_count: int = 16000,
    **kwargs,
) -> RecordingResult:
    """Supply a complete result envelope without loading audio or metric backends."""
    configuration = configuration or EvaluationConfig(metrics=("stoi",))
    return RecordingResult(
        inference_hash="inference_with_suffix",
        evaluation_id=evaluation_identity(configuration),
        configuration=configuration,
        sources=AudioSources(
            AudioSource(f"dataset/{name}.wav", "mixture-hash", 48000, 1),
            AudioSource(f"dataset/{name}_reference.wav", "reference-hash", 16000, 2),
            AudioSource(
                f"dataset/{name}_separated_inference_with_suffix.wav", "separation-hash", 16000, 1 if target_only else 2
            ),
        ),
        sample_count=sample_count,
        channels={
            "T": target or channel_result(configuration),
            "R": residual or channel_result(configuration, available=not target_only),
        },
        **kwargs,
    )


def scored(value: float, interval: Interval | None = None, **kwargs) -> IntervalMetricResult:
    """Construct one reference-utterance score."""
    return IntervalMetricResult(interval or Interval(0, 8000), "reference_utterance", "scored", value, **kwargs)


def summary(*results: RecordingResult, **kwargs) -> dict:
    """Summarize a nonempty identity group with test-specific run provenance."""
    return summarize_results(
        results, configuration=results[0].configuration, inference_hash=results[0].inference_hash, **kwargs
    )


def word_result(substitutions: int, deletions: int, insertions: int, reference_tokens: int) -> TokenErrorResult:
    """Mark a synthetic English alignment as scored."""
    counts = TokenCounts(substitutions, deletions, insertions, reference_tokens, "word", "en")
    return TokenErrorResult("scored", counts)


def test_pool_utterances_instead_of_recording_means() -> None:
    config = EvaluationConfig(metrics=("stoi",))
    first = recording("a", target=channel_result(config, metrics={"stoi": (scored(0),)}))
    second = recording(
        "b",
        target=channel_result(
            config, metrics={"stoi": (scored(1), scored(1, Interval(8000, 16000)), scored(1, Interval(16000, 24000)))}
        ),
        sample_count=24000,
    )

    result = summary(first, second)["channels"]["T"]["metrics"]["stoi"]

    assert result["distribution"]["count"] == 4
    assert result["distribution"]["mean"] == 0.75
    assert result["distribution"]["p10"] == pytest.approx(0.3)
    assert result["distribution"]["q1"] == 0.75
    assert result["coverage"]["scored_per_candidate"] == 1


def test_partial_failures_and_coverage_do_not_discard_other_metrics_or_channels() -> None:
    config = EvaluationConfig(metrics=("stoi", "pesq"))
    candidates = (
        scored(0),
        IntervalMetricResult(Interval(8000, 12000), "reference_utterance", "ineligible", reason="too_short"),
        IntervalMetricResult(Interval(12000, 20000), "reference_utterance", "undefined", reason="zero_energy"),
        IntervalMetricResult(Interval(20000, 28000), "reference_utterance", "failed", reason="metric_backend_error"),
    )
    record = recording(
        configuration=config,
        target=channel_result(config, metrics={"stoi": candidates, "pesq": (scored(3),)}),
        residual=channel_result(config, metrics={"stoi": (scored(0.8),)}),
        sample_count=28000,
    )
    result = summary(record)
    target = result["channels"]["T"]["metrics"]

    assert target["stoi"]["distribution"]["mean"] == 0
    assert target["pesq"]["distribution"]["mean"] == 3
    assert result["channels"]["R"]["metrics"]["stoi"]["distribution"]["mean"] == 0.8
    assert target["stoi"]["coverage"] == {
        "candidates": 4,
        "eligible": 3,
        "scored": 1,
        "ineligible": 1,
        "undefined": 1,
        "failed": 1,
        "scored_per_candidate": 0.25,
        "scored_per_eligible": 1 / 3,
        "reasons": {
            "ineligible": {"too_short": 1},
            "undefined": {"zero_energy": 1},
            "failed": {"metric_backend_error": 1},
        },
    }
    assert result["recordings"]["failed"] == 1


def test_improvements_pool_paired_differences_and_keep_unpaired_output_scores() -> None:
    config = EvaluationConfig(metrics=("si_sdri", "overlap_si_sdri"))
    target = channel_result(
        config,
        metrics={
            "si_sdri": (
                scored(2, input_score=-1, output_score=1),
                scored(6, Interval(8000, 16000), input_score=2, output_score=8),
                IntervalMetricResult(
                    Interval(16000, 24000),
                    "reference_utterance",
                    "undefined",
                    reason="zero_energy_baseline",
                    output_score=12,
                ),
            ),
            "overlap_si_sdri": (
                IntervalMetricResult(
                    Interval(4000, 12000), "reference_overlap", "scored", 8, input_score=1, output_score=9
                ),
            ),
        },
    )
    result = summary(recording(configuration=config, target=target, sample_count=24000))["channels"]["T"]["metrics"]

    assert result["si_sdri"]["distribution"]["mean"] == 4
    assert result["si_sdri"]["input_scores"]["count"] == 2
    assert result["si_sdri"]["output_scores"]["mean"] == 7
    assert result["overlap_si_sdri"]["distribution"]["mean"] == 8
    with pytest.raises(ValueError, match="paired"):
        channel_result(config, metrics={"si_sdri": (scored(2),)})
    with pytest.raises(ValueError, match="match"):
        channel_result(config, metrics={"si_sdri": (scored(2, input_score=1, output_score=4),)})


def test_activity_and_ter_use_summed_counts_including_empty_reference_insertions() -> None:
    config = EvaluationConfig(metrics=("activity", "ter"))
    first = recording(
        "a",
        configuration=config,
        target=channel_result(
            config,
            activity=ActivityResult("scored", ActivityCounts(1, 0, 0, 10)),
            ter=word_result(0, 1, 0, 1),
            reference_active_samples=1000,
        ),
        residual=channel_result(
            config,
            available=False,
            activity=ActivityResult("unavailable", reason="missing_output_channel"),
            ter=TokenErrorResult("unavailable", reason="missing_output_channel"),
        ),
        target_only=True,
    )
    second = recording(
        "b",
        configuration=config,
        target=channel_result(
            config,
            activity=ActivityResult("scored", ActivityCounts(1, 8, 0, 10)),
            ter=word_result(1, 0, 0, 9),
        ),
        residual=first.channels["R"],
        target_only=True,
    )
    third = recording(
        "c",
        configuration=config,
        target=channel_result(
            config,
            activity=ActivityResult("scored", ActivityCounts(0, 2, 0, 10)),
            ter=word_result(0, 0, 3, 0),
            reference_active_samples=0,
        ),
        residual=first.channels["R"],
        target_only=True,
    )

    target = summary(first, second, third)["channels"]["T"]

    assert target["activity"]["precision"] == 2 / 12
    assert target["activity"]["recall"] == 1
    assert target["activity"]["f1"] == 4 / 14
    assert target["activity"]["coverage"]["scored_frames"] == 30
    assert target["activity"]["coverage"]["candidate_frames"] == 30
    assert target["ter"]["ter"] == 0.5
    assert target["ter"]["languages"]["en"]["insertions"] == 3
    assert target["ter"]["languages"]["en"]["empty_reference_recordings"] == 1
    assert target["inactive_reference_channels"] == 1
    assert target["active_output_frames_on_inactive_reference"] == 2
    assert summary(third)["channels"]["T"]["ter"]["ter"] is None


def test_ter_language_weighting_keeps_target_and_residual_independent() -> None:
    """Pool edits per language, renormalize over known eligible activity, and isolate T and R."""
    config = EvaluationConfig(metrics=("ter",))

    def channel(language, token_type, edits, activity):
        """Create one scored channel with explicit language and reference activity."""
        counts = TokenCounts(*edits, token_type, language)
        outcome = TokenErrorResult("scored", counts)
        return channel_result(config, ter=outcome, reference_active_samples=activity)

    missing = TokenErrorResult("unavailable", reason="missing_output_channel")
    failed = TokenErrorResult("failed", reason="separated_transcription_error")
    rows = [
        (channel("en", "word", (0, 1, 0, 4), 1000), channel("ja", "character", (1, 1, 0, 4), 1000)),
        (channel("ja", "character", (1, 0, 0, 10), 3000), channel("en", "word", (1, 0, 0, 10), 4000)),
        (
            channel("en", "word", (0, 0, 1, 0), 0),
            channel_result(config, available=False, ter=missing, reference_active_samples=6000),
        ),
        (channel("fr", "word", (0, 0, 2, 0), 2000), channel("ja", "character", (0, 0, 1, 0), 0)),
        (channel("zh", "character", (0, 0, 0, 3), None), channel("ja", "character", (0, 0, 0, 1), None)),
        (
            channel_result(
                config, ter=failed, reference_transcript=Transcript("Text", "text", "en"), reference_active_samples=1000
            ),
            channel_result(config, ter=failed, reference_active_samples=500),
        ),
    ]
    results = [
        recording(str(i), configuration=config, target=t, residual=r, target_only=r.status == "unavailable")
        for i, (t, r) in enumerate(rows)
    ]
    assert parse_result(strict_json_dumps(results[0])) == results[0]
    channels = summary(*results)["channels"]
    target, residual = channels["T"]["ter"], channels["R"]["ter"]
    assert target["ter"] == pytest.approx(0.26)
    assert residual["ter"] == pytest.approx(0.2)
    assert target["reference_active_samples"] == 7000
    assert residual["reference_active_samples"] == 11500
    assert target["weighted_reference_active_samples"] == residual["weighted_reference_active_samples"] == 5000
    assert target["excluded_reference_active_samples"] == 2000
    assert residual["excluded_reference_active_samples"] == 6500
    for channel in (target, residual):
        assert sum(language["weight"] for language in channel["languages"].values()) == pytest.approx(1.0)
    assert target["unknown_reference_activity_recordings"] == residual["unknown_reference_activity_recordings"] == 1
    assert target["languages"]["en"]["ter"] == 0.5
    assert target["languages"]["en"]["weight"] == 0.4
    assert residual["languages"]["en"]["weight"] == 0.8
    assert residual["languages"]["ja"]["ter"] == 0.6
    assert residual["languages"]["ja"]["token_type"] == "character"
    assert residual["languages"]["ja"]["reference_tokens"] == 5
    assert target["languages"]["fr"]["ter"] is None
    assert target["languages"]["fr"]["insertions"] == 2
    assert target["languages"]["fr"]["reference_activity_share"] == 2000 / 7000
    assert target["languages"]["fr"]["weight"] == 0
    assert target["languages"]["zh"]["ter"] == 0
    assert target["languages"]["zh"]["weight"] == 0


def test_zero_denominators_empty_distributions_and_missing_residuals() -> None:
    config = EvaluationConfig(metrics=("stoi", "activity", "ter"))
    target = channel_result(
        config, activity=ActivityResult("scored", ActivityCounts(0, 0, 0, 10)), ter=word_result(0, 0, 0, 0)
    )
    residual = channel_result(
        config,
        available=False,
        activity=ActivityResult("unavailable", reason="missing_output_channel"),
        ter=TokenErrorResult("unavailable", reason="missing_output_channel"),
    )
    result = summary(recording(configuration=config, target=target, residual=residual, target_only=True))

    assert result["recordings"]["target_only"] == 1
    assert result["channels"]["R"]["metrics"]["stoi"]["recordings_by_status"]["unavailable"] == 1
    assert result["channels"]["T"]["ter"]["ter"] is None
    assert all(result["channels"]["T"]["activity"][name] is None for name in ("precision", "recall", "f1"))
    assert result["channels"]["T"]["metrics"]["stoi"]["coverage"]["scored_per_candidate"] is None
    assert result["channels"]["R"]["metrics"]["stoi"]["distribution"]["mean"] is None
    assert json.loads(strict_json_dumps(result))


def test_activity_and_ter_failures_preserve_other_scores_and_reduce_coverage() -> None:
    config = EvaluationConfig(metrics=("activity", "ter", "stoi"))
    target = channel_result(
        config,
        metrics={"stoi": (scored(0.8),)},
        activity=ActivityResult("failed", reason="vad_failed"),
        ter=TokenErrorResult("failed", reason="transcription_failed"),
    )
    residual = channel_result(
        config,
        activity=ActivityResult("scored", ActivityCounts(1, 0, 0, 2)),
        ter=word_result(0, 0, 0, 1),
        reference_active_samples=1000,
    )
    record = recording(configuration=config, target=target, residual=residual, sample_count=1601)
    result = summary(record)

    assert result["channels"]["T"]["activity"]["coverage"] == {
        "candidate_recordings": 1,
        "scored_recordings": 0,
        "scored_per_candidate": 0,
        "candidate_frames": 2,
        "scored_frames": 0,
        "scored_per_candidate_frame": 0,
    }
    assert result["channels"]["T"]["ter"]["coverage"]["scored_per_candidate"] == 0
    assert result["channels"]["T"]["metrics"]["stoi"]["distribution"]["mean"] == 0.8
    assert result["channels"]["R"]["ter"]["ter"] == 0
    assert result["recordings"]["failed"] == 1
    assert reuse(strict_json_dumps(record), record) is None


def test_prototype_coverage_and_silent_diagnostics_are_separate() -> None:
    config = EvaluationConfig(metrics=("speaker_cosine",))
    reference = Interval(0, 48000)
    missing = Interval(48000, 56000)
    separated = Interval(0, 48000)
    target = channel_result(
        config,
        prototype=ReferencePrototypeExtractionResult(
            "available",
            (
                ReferenceEmbeddingExtractionResult(reference, "scored"),
                ReferenceEmbeddingExtractionResult(missing, "ineligible", "too_short"),
            ),
        ),
        reference_utterances=(SpeechRegion(reference, 48000), SpeechRegion(missing, 8000)),
        separated_utterances=(SpeechRegion(separated, 48000),),
        metrics={"speaker_cosine": (IntervalMetricResult(separated, "separated_utterance", "scored", -0.25),)},
        separated_missing_utterances=(missing,),
    )
    residual = channel_result(
        config, prototype=ReferencePrototypeExtractionResult("unavailable", reason="no_reference_utterances")
    )
    record = recording(configuration=config, target=target, residual=residual, sample_count=56000)
    result = summary(record)["channels"]["T"]

    assert result["prototype"]["coverage"]["candidates"] == 2
    assert result["metrics"]["speaker_cosine"]["coverage"]["candidates"] == 1
    assert result["metrics"]["speaker_cosine"]["distribution"]["mean"] == -0.25
    assert result["separated_missing_utterance_count"] == 1
    assert target.prototype.extractions[0].interval is reference
    assert target.metrics["speaker_cosine"].interval_results[0].interval is separated
    assert target.separated_missing_utterances[0] is missing
    assert parse_result(strict_json_dumps(record)) == record
    with pytest.raises(ValueError, match="eligible extractions"):
        ReferencePrototypeExtractionResult(
            "available",
            (
                ReferenceEmbeddingExtractionResult(reference, "scored"),
                ReferenceEmbeddingExtractionResult(missing, "failed", "extraction_error"),
            ),
        )


def test_empty_and_singleton_distributions() -> None:
    assert distribution([]) == {
        "count": 0,
        **dict.fromkeys(("mean", "sd", "min", "p10", "q1", "median", "q3", "p90", "max")),
    }
    assert distribution([2]) == {
        "count": 1,
        "sd": 0,
        **dict.fromkeys(("mean", "min", "p10", "q1", "median", "q3", "p90", "max"), 2),
    }
    assert coverage([])["scored_per_eligible"] is None
    assert (
        coverage([IntervalMetricResult(Interval(0, 4000), "reference_utterance", "ineligible", reason="too_short")])[
            "eligible"
        ]
        == 0
    )


def test_empty_and_all_invalid_groups_have_strict_zero_count_summaries() -> None:
    config = EvaluationConfig(metrics=("stoi",))
    empty = summarize_results([], configuration=config, inference_hash="known", selected_mixtures=("dataset/a.wav",))
    assert empty["recordings"]["total"] == 0
    assert empty["selection"]["mixture_paths"] == ["dataset/a.wav"]
    assert empty["channels"]["T"]["metrics"]["stoi"]["distribution"]["mean"] is None
    invalid = recording(status="invalid", error=RecordingError("dataset/a.wav", "unreadable"))
    result = summary(invalid)
    assert result["recordings"] == {
        "total": 1,
        "processed": 0,
        "invalid": 1,
        "reused": 0,
        "target_only": 0,
        "failed": 0,
    }
    assert json.loads(strict_json_dumps(result))


@pytest.mark.parametrize("component", ("value", "input_score", "output_score"))
@pytest.mark.parametrize("value", (float("nan"), float("inf"), -float("inf")))
def test_nonfinite_metric_backend_scores_become_failed_null_interval_results(component: str, value: float) -> None:
    interval_result = scored(2, **{component: value}) if component != "value" else scored(value)
    assert interval_result.status == "failed"
    assert interval_result.reason == "nonfinite_score"
    assert interval_result.value is None
    assert getattr(interval_result, component) is None
    assert json.loads(strict_json_dumps(interval_result))["value"] is None


@pytest.mark.parametrize("value", (float("nan"), float("inf"), -float("inf")))
def test_strict_serialization_and_distribution_reject_nonfinite_values(value: float) -> None:
    with pytest.raises(ValueError):
        strict_json_dumps({"value": value})
    with pytest.raises(ValueError):
        distribution([value])


def test_json_round_trip_and_atomic_write(tmp_path: Path) -> None:
    config = EvaluationConfig(metrics=("stoi",), parameters={"unicode": "é", "nested": [None, True, 0.5]})
    interval = Interval(0, 8000)
    record = recording(
        configuration=config,
        target=channel_result(
            config,
            metrics={"stoi": (scored(0.5, interval),)},
            reference_vad=(Interval(0, 3000), Interval(5000, 8000)),
            reference_utterances=(SpeechRegion(interval, 6000),),
        ),
    )
    path = tmp_path / "result.json"
    write_result(path, record)

    assert parse_result(path.read_text()) == record
    data = json.loads(path.read_text())
    assert data["configuration"]["package_version"] == __version__
    assert "output_channels" not in data
    assert data["channels"]["T"]["reference_vad"] == [{"start": 0, "end": 3000}, {"start": 5000, "end": 8000}]
    stored_region = data["channels"]["T"]["reference_utterances"][0]
    stored_score = data["channels"]["T"]["metrics"]["stoi"]["interval_results"][0]
    assert stored_region == {"interval": {"start": 0, "end": 8000}, "active_samples": 6000}
    assert stored_score["interval"] == stored_region["interval"]
    assert stored_score["interval_source"] == "reference_utterance"
    assert set(tmp_path.iterdir()) == {path}
    write_result(path, replace(record, status="failed"))
    assert parse_result(path.read_text()).status == "failed"


def test_atomic_write_preserves_existing_file_on_replace_error(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "result.json"
    path.write_text("original")

    def fail_replace(*args) -> None:
        """Simulate a filesystem failure at the atomic replacement boundary."""
        raise OSError("replace failed")

    monkeypatch.setattr("realtime_speech_separation.evaluation.reporting.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        write_result(path, recording())
    assert path.read_text() == "original"
    assert set(tmp_path.iterdir()) == {path}


def test_identity_uses_semantics_versions_assets_and_package_version() -> None:
    config = EvaluationConfig(metrics=("stoi", "pesq"), parameters={"b": 2, "a": 1})
    assert evaluation_identity(config) == evaluation_identity(
        replace(config, metrics=("pesq", "stoi", "stoi"), parameters={"a": 1, "b": 2})
    )
    for change in (
        {"metrics": ("stoi",)},
        {"parameters": {"a": 2, "b": 2}},
        {"metric_backend_versions": {"numpy": "different"}},
        {"vad_backend_version": "different"},
        {"speaker_backend_version": "different"},
        {"asr_backend_version": "different"},
        {"model_digests": {"vad": "different"}},
        {"package_version": "next"},
    ):
        assert evaluation_identity(config) != evaluation_identity(replace(config, **change))
    assert selection_identity() == "all"
    assert selection_identity(("AMI", "fisher", "ami")) == selection_identity(("FISHER", "ami"))
    assert selection_identity(("ami",)) != selection_identity(("fisher",))


def test_content_digest_tracks_content_not_filename(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    first.write_bytes(b"same")
    second.write_bytes(b"same")
    assert content_digest(first) == content_digest(second)
    second.write_bytes(b"changed")
    assert content_digest(first) != content_digest(second)


def reuse(payload: str, record: RecordingResult, **kwargs) -> RecordingResult | None:
    """Attempt cache reuse with default validity keys from a result."""
    return compatible_result(
        payload,
        **{
            "configuration": record.configuration,
            "inference_hash": record.inference_hash,
            "sources": record.sources,
            **kwargs,
        },
    )


def test_compatible_result_checks_all_sources_and_configuration() -> None:
    record = recording()
    payload = strict_json_dumps(record)
    assert reuse(payload, record) == record
    assert reuse(payload, record, inference_hash="other") is None
    assert reuse(payload, record, configuration=replace(record.configuration, parameters={"changed": True})) is None
    for name in ("mixture", "reference", "separated"):
        source = getattr(record.sources, name)
        for changes in ({"sha256": "changed"}, {"sha256": None}, {"path": "other.wav"}):
            assert reuse(payload, record, sources=replace(record.sources, **{name: replace(source, **changes)})) is None
    # Native metadata is informational; content hashes establish actual source validity.
    assert (
        reuse(
            payload,
            record,
            sources=replace(record.sources, mixture=replace(record.sources.mixture, native_sample_rate=None)),
        )
        == record
    )


def test_published_package_version_is_recorded_and_controls_result_reuse() -> None:
    current = recording()
    previous_config = replace(current.configuration, package_version="previous-release")
    previous = replace(current, configuration=previous_config, evaluation_id=evaluation_identity(previous_config))
    payload = strict_json_dumps(previous)

    assert parse_result(payload).configuration.package_version == "previous-release"
    assert reuse(payload, current) is None
    assert reuse(payload, previous) == previous
    assert summary(current)["configuration"]["package_version"] == __version__
    assert summary(current)["percentile_method"] == "linear"
    assert "percentile_method" not in asdict(current.configuration)


def test_output_channels_is_derived_and_not_serialized() -> None:
    stereo = recording()
    mono = recording(target_only=True)

    assert stereo.output_channels == ("T", "R")
    assert mono.output_channels == ("T",)
    assert mono.channels.keys() == stereo.channels.keys() == {"T", "R"}
    assert parse_result(strict_json_dumps(mono)).output_channels == ("T",)
    with pytest.raises(FrozenInstanceError):
        mono.output_channels = ("T", "R")


@pytest.mark.parametrize("payload", ("", "{", "{}", "null", "[]", '{"si_sdr": [1, 2]}'))
def test_malformed_legacy_or_interrupted_results_are_not_reused(payload: str) -> None:
    assert reuse(payload, recording()) is None


@pytest.mark.parametrize(
    "mutation",
    (
        lambda data: data["configuration"].pop("package_version"),
        lambda data: data.update(evaluation_id="wrong"),
        lambda data: data.pop("channels"),
        lambda data: data["channels"]["T"].pop("ter"),
        lambda data: data["channels"]["T"]["metrics"].pop("stoi"),
        lambda data: data["channels"]["T"]["metrics"]["stoi"].update(status="disabled"),
        lambda data: data["channels"]["T"]["metrics"]["stoi"].update(
            status="unavailable", reason="missing_metric_backend"
        ),
        lambda data: data.update(sample_count=True),
        lambda data: data.update(sample_count=1.5),
        lambda data: data.update(status="unknown"),
        lambda data: data.update(extra="unknown"),
    ),
)
def test_structurally_incompatible_results_are_not_reused(mutation) -> None:
    record = recording()
    data = json.loads(strict_json_dumps(record))
    mutation(data)
    assert reuse(json.dumps(data), record) is None


def test_nonfinite_or_duplicate_json_is_not_reused() -> None:
    record = recording()
    payload = strict_json_dumps(record)
    assert reuse(payload.replace('"sample_count": 16000', '"sample_count": NaN'), record) is None
    assert (
        reuse(payload.replace('"sample_count": 16000', '"sample_count": 16000, "sample_count": 16000'), record) is None
    )
    with pytest.raises(ValueError):
        strict_json_dumps({1: "lossy key"})


def test_ineligible_and_undefined_results_are_reusable_but_partial_failures_are_not() -> None:
    config = EvaluationConfig(metrics=("stoi",))
    for status in ("ineligible", "undefined", "failed"):
        record = recording(
            target=channel_result(
                config,
                metrics={
                    "stoi": (IntervalMetricResult(Interval(0, 8000), "reference_utterance", status, reason="reason"),)
                },
            )
        )
        assert (reuse(strict_json_dumps(record), record) is not None) == (status != "failed")
    failed = recording(status="failed")
    invalid = recording(status="invalid", error=RecordingError("dataset/a.wav", "unreadable"))
    assert reuse(strict_json_dumps(failed), failed) is None
    assert reuse(strict_json_dumps(invalid), invalid) is None


def test_grouping_selection_and_cached_result_provenance() -> None:
    first, second = recording("a"), recording("b")
    changed_inference = replace(second, inference_hash="another")
    config = replace(second.configuration, parameters={"changed": True})
    changed_evaluation = replace(second, configuration=config, evaluation_id=evaluation_identity(config))
    assert len(group_results((first, second, changed_inference, changed_evaluation))) == 3
    before = asdict(first)
    report = summary(first, filter_terms=("DATASET", "dataset"), cached_result_paths=(first.sources.separated.path,))
    assert report["recordings"]["reused"] == 1
    assert report["recordings"]["processed"] == 1
    assert report["selection"]["filter_terms"] == ("dataset",)
    assert report["selection"]["mixture_paths"] == [first.sources.mixture.path]
    assert report["evaluation_id"] == first.evaluation_id
    assert asdict(first) == before
    for other in (changed_inference, changed_evaluation):
        with pytest.raises(ValueError, match="identities"):
            summary(first, other)
    with pytest.raises(ValueError, match="Duplicate"):
        summary(first, first)
    with pytest.raises(ValueError, match="selected"):
        summary(first, cached_result_paths=(second.sources.separated.path,))


def test_empty_report_keeps_recording_csv_schema(tmp_path: Path) -> None:
    """An explicitly known empty group has zero counts and the complete CSV header."""
    record = recording()
    kwargs = {"configuration": record.configuration, "inference_hash": record.inference_hash}
    write_reports(tmp_path, [record], **kwargs)
    (csv_path,) = tmp_path.glob("metrics_*.csv")
    with csv_path.open(newline="") as stream:
        header, _ = csv.reader(stream)

    write_reports(tmp_path, [], **kwargs)
    with csv_path.open(newline="") as stream:
        assert list(csv.reader(stream)) == [header]
    (summary_path,) = tmp_path.glob("summary_*.json")
    summary = json.loads(summary_path.read_text())
    assert all(count == 0 for count in summary["recordings"].values())


@pytest.mark.parametrize(
    "make_invalid",
    (
        lambda: Interval(3, 2),
        lambda: Interval(0, 0),
        lambda: SpeechRegion(Interval(0, 10), 11),
        lambda: SpeechRegion(Interval(0, 10), -1),
        lambda: ActivityCounts(1, 1, 1, 2),
        lambda: TokenCounts(2, 1, 0, 2, "word", "en"),
        lambda: TokenCounts(0, 0, -1, 0, "word", "en"),
        lambda: ActivityResult("failed"),
        lambda: ChannelResult(ter=word_result(0, 0, 0, 0)),
        lambda: IntervalMetricResult(Interval(0, 8000), "reference_utterance", "undefined"),
        lambda: IntervalMetricResult(Interval(0, 8000), "reference_utterance", "scored"),
        lambda: EvaluationConfig(metrics=("unknown",)),
        lambda: EvaluationConfig(sample_rate=8000),
    ),
)
def test_record_invariants_fail_early(make_invalid) -> None:
    with pytest.raises(ValueError):
        make_invalid()


def test_recording_error_exclusions_distinguish_partial_empty_and_undefined() -> None:
    """Count entire exclusions once without discarding partial scores or valid empty VAD."""
    config = EvaluationConfig(metrics=("stoi",))
    interval_failure = IntervalMetricResult(
        Interval(0, 8000), "reference_utterance", "failed", reason="backend_error: detail"
    )
    second_failure = replace(interval_failure, interval=Interval(8000, 16000))
    undefined = IntervalMetricResult(Interval(0, 8000), "reference_utterance", "undefined", reason="undefined_signal")
    outcomes = (
        MetricResult("enabled", (scored(0),)),
        MetricResult("enabled"),
        MetricResult("failed", reason="reference_vad_error"),
        MetricResult("enabled", (interval_failure, second_failure)),
        MetricResult("enabled", (interval_failure, scored(0.8, Interval(8000, 16000)))),
        MetricResult("enabled", (undefined,)),
    )
    records = []
    for index, outcome in enumerate(outcomes):
        target = channel_result(config)
        target = replace(target, metrics={**target.metrics, "stoi": outcome})
        records.append(recording(str(index), configuration=config, target=target, target_only=True))
    result = summary(*records)
    target = result["channels"]["T"]["metrics"]["stoi"]
    assert target["recording_coverage"] == {
        "candidate_recordings": 6,
        "scored_recordings": 2,
        "no_candidate_recordings": 1,
        "excluded_due_to_errors": 2,
        "partially_failed_recordings": 1,
        "exclusion_reasons": {"backend_error": 1, "reference_vad_error": 1},
    }
    assert target["distribution"]["mean"] == 0.4
    assert result["channels"]["R"]["metrics"]["stoi"]["recording_coverage"]["candidate_recordings"] == 0
    failed = records[2]
    assert parse_result(strict_json_dumps(failed)) == failed
    assert (
        compatible_result(
            strict_json_dumps(failed),
            configuration=config,
            inference_hash=failed.inference_hash,
            sources=failed.sources,
        )
        is None
    )


def test_count_measurement_error_exclusions() -> None:
    """Activity/ASR execution failures have recording exclusion reasons too."""
    config = EvaluationConfig(metrics=("activity", "ter"))
    target = channel_result(
        config,
        activity=ActivityResult("failed", reason="reference_vad_backend_error: runtime details"),
        ter=TokenErrorResult("failed", reason="asr_backend_error: runtime details"),
    )
    result = summary(recording(configuration=config, target=target, residual=target))["channels"]["T"]
    for metric, reason in (("activity", "reference_vad_backend_error"), ("ter", "asr_backend_error")):
        assert result[metric]["recording_coverage"]["excluded_due_to_errors"] == 1
        assert result[metric]["recording_coverage"]["exclusion_reasons"] == {reason: 1}


def test_failed_metric_contract() -> None:
    """Preprocessing failures need reasons and cannot fabricate interval candidates."""
    with pytest.raises(ValueError, match="reason"):
        MetricResult("failed")
    with pytest.raises(ValueError, match="Only enabled"):
        MetricResult("failed", (scored(1),), reason="reference_vad_error")
