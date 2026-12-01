"""Synthetic end-to-end CLI tests with offline evaluation resources."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import soundfile as sf

from realtime_speech_separation.eval_cli import main as cli_main
from realtime_speech_separation.evaluation import pipeline, speaker
from realtime_speech_separation.evaluation.asr import DEFAULT_ASR_MODEL_NAME, AsrBackendError
from realtime_speech_separation.evaluation.metrics import CHARACTER_TOKEN_LANGUAGES, DnsmosP808, MetricScore
from realtime_speech_separation.evaluation.reporting import parse_result, result_path, selection_identity
from realtime_speech_separation.evaluation.speaker import MODEL_NAME, WeSpeaker
from realtime_speech_separation.evaluation.types import (
    ALL_METRICS,
    INTERVAL_METRICS,
    Interval,
    TokenCounts,
    TokenErrorResult,
    Transcript,
)
from realtime_speech_separation.evaluation.vad import (
    OVERLAP_MIN_ACTIVE_SAMPLES,
    UTTERANCE_MIN_ACTIVE_SAMPLES,
    SileroVad,
    VadBackendError,
)


def main(argv: list[str]) -> int:
    """Simulate separate CLI processes while retaining the in-process backend fakes."""
    with patch.object(pipeline, "_PIPELINE_SLOT", Lock()):
        return cli_main(argv)


def test_pipeline_requires_factory() -> None:
    """Direct construction cannot bypass the process-wide factory guard."""
    with pytest.raises(TypeError, match=r"Use EvaluationPipeline\.create\(\)"):
        pipeline.EvaluationPipeline()


def test_cli_allows_only_one_pipeline_per_process(tmp_path, core_runtime, caplog) -> None:
    """Reject a second run before it initializes backends, even with a different filter."""
    write_triple(tmp_path)
    args = ["--input_dir", str(tmp_path), "--metrics", "activity"]
    with patch.object(pipeline, "_PIPELINE_SLOT", Lock()):
        assert cli_main(args) == 0
        assert cli_main([*args, "--input_filter", tmp_path.name]) == 1
    assert core_runtime.loads == {"vad": 1}
    assert "Start another rtss.eval process with a different --input_filter" in caplog.text


def test_cli_releases_pipeline_slot_after_failed_preflight(tmp_path, core_runtime) -> None:
    """A failed attempt leaves the slot available for a successful setup."""
    write_triple(tmp_path)
    args = ["--input_dir", str(tmp_path), "--metrics", "activity"]
    with patch.object(pipeline, "_PIPELINE_SLOT", Lock()):
        assert cli_main([*args, "--input_filter", "unmatched"]) == 0
        with patch.object(pipeline, "SileroVad", side_effect=RuntimeError("preflight failed")):
            assert cli_main(args) == 1
        assert cli_main(args) == 0


@pytest.fixture
def core_runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Inject resources at their preflight boundary, exercising the rest of the CLI."""
    state = SimpleNamespace(
        loads=Counter(),
        devices={},
        vad_calls=[],
        scores=[],
        metric_failure=False,
        vad_failure=None,
        separated_timing={},
        vad_intervals={},
        metric_parameters={},
        visqol_model_digest="model-a",
        dnsmos_model_digests={"dnsmos/model_v8.onnx": "p808-a", "dnsmos/sig_bak_ovr.onnx": "companion-a"},
        dnsmos_scores=[],
        speaker_model_digest="speaker-a",
        speaker_embeddings={},
        speaker_errors={},
        speaker_calls=[],
    )

    class Detector:
        """Return distinct reference T/R timing and matching output timing."""

        backend_version = "test-vad"
        torch_version = "test-torch"
        model_digest = "test-model"

        def __init__(self, *, device):
            """Track once-per-invocation model initialization."""
            state.loads["vad"] += 1
            state.devices["vad"] = device
            self.parameters = {"threshold": 0.5, "device": str(device)}

        def __call__(self, samples):
            """Map synthetic channel identifiers to independent speech intervals."""
            identifier = round(float(samples[0]))
            state.vad_calls.append(identifier)
            failures = state.vad_failure if isinstance(state.vad_failure, tuple) else (state.vad_failure,)
            if identifier in failures:
                raise VadBackendError("test VAD failure")
            if identifier in state.vad_intervals:
                return state.vad_intervals[identifier]
            if identifier == 0:
                return ()
            default = (0, 10000) if identifier in (1, 3) else (6000, 16000)
            start, end = state.separated_timing.get(identifier, default)
            return (Interval(min(start, max(0, len(samples) - 3200)), min(end, len(samples))),)

    def adapter_factory(family, *, device=None):
        """Create deterministic functions with version/settings provenance."""
        state.loads[family] += 1

        def score(reference, estimate):
            """Retain actual slices so tests can inspect channel/interval identity."""
            state.scores.append((family, reference.copy(), estimate.copy()))
            if state.metric_failure and family == "si_sdr" and round(float(estimate[0])) == 3:
                return MetricScore("failed", reason="test_metric_failure")
            return MetricScore("scored", float(reference[0]) + 10 * float(estimate[0]))

        score.versions = {family: "test"}
        score.intrusive = True
        score.parameters = {"test": True, "min_active_samples": UTTERANCE_MIN_ACTIVE_SAMPLES}
        if family == "si_sdr":
            state.devices[family] = device
            score.parameters["device"] = str(device)
            score.parameters["min_active_samples"] = OVERLAP_MIN_ACTIVE_SAMPLES
        score.parameters.update(state.metric_parameters.get(family, {}))
        if family == "visqol":
            score.model_digest = state.visqol_model_digest
        return score

    def dnsmos_factory(*, device="cpu"):
        """Load a fake nonintrusive adapter that receives separated audio only."""
        state.loads["dnsmos_p808"] += 1
        state.devices["dnsmos_p808"] = device

        def score(estimate):
            """Retain the waveform actually passed to DNSMOS."""
            state.dnsmos_scores.append(estimate.copy())
            return MetricScore("scored", float(estimate[0]))

        score.versions = {"onnxruntime": "test"}
        score.intrusive = False
        score.parameters = {
            "test": True,
            "min_active_samples": UTTERANCE_MIN_ACTIVE_SAMPLES,
            **state.metric_parameters.get("dnsmos_p808", {}),
        }
        if str(device) != "cpu":
            score.parameters.update(device=str(device), provider="CUDAExecutionProvider")
        score.model_digests = state.dnsmos_model_digests.copy()
        return score

    class FakeSpeaker(WeSpeaker):
        """Provide a fake extractor with real pipeline eligibility and cosine scoring."""

        def __init__(self, model_path=None, *, device="cpu"):
            """Track initialization and supply provenance without loading the ONNX session."""
            model_path = speaker.cached_speaker_model() if model_path is None else model_path.expanduser()
            state.loads["speaker"] += 1
            state.devices["speaker"] = device
            state.speaker_model_path = model_path
            self.backend_version = "test-speaker"
            self.versions = {"torchaudio": "test", "onnxruntime": "test"}
            self.parameters = {"min_active_samples": 48000}
            if str(device) != "cpu":
                self.parameters.update(device=str(device), provider="CUDAExecutionProvider")
            self.model_digest = state.speaker_model_digest

        def __call__(self, samples):
            """Resolve an extraction outcome by waveform marker and log the slice length."""
            marker = round(float(samples[0]), 2)
            state.speaker_calls.append((marker, len(samples)))
            if marker in state.speaker_errors:
                status, reason = state.speaker_errors[marker]
                return None, status, reason
            vector = state.speaker_embeddings.get(marker, (1, 0))
            return np.array(vector, dtype=np.float64), "scored", None

    monkeypatch.setattr(pipeline, "SileroVad", Detector)
    monkeypatch.setattr(pipeline, "SiSdr", lambda *, device: adapter_factory("si_sdr", device=device))
    monkeypatch.setattr(pipeline, "Stoi", lambda: adapter_factory("stoi"))
    monkeypatch.setattr(pipeline, "Pesq", lambda: adapter_factory("pesq"))
    monkeypatch.setattr(pipeline, "Visqol", lambda: adapter_factory("visqol"))
    monkeypatch.setattr(pipeline, "DnsmosP808", dnsmos_factory)
    monkeypatch.setattr(pipeline, "WeSpeaker", FakeSpeaker)
    return state


def write_triple(
    root: Path, name: str = "call_name", channels: int = 2, variants=("config_with_suffix",), sample_count: int = 16000
) -> Path:
    """Write float WAVs with identifiable T/R, mixture, and separated samples."""
    mixture_file = root / f"{name}.wav"
    mixture_file.parent.mkdir(parents=True, exist_ok=True)
    ramp = np.linspace(0, 0.2, sample_count, dtype=np.float32)
    reference = np.stack((1 + ramp, 2 + ramp), axis=1)
    separated = np.stack((3 + ramp, 4 + ramp), axis=1)[:, :channels]
    sf.write(mixture_file, 5 + ramp, 16000, subtype="FLOAT")
    sf.write(root / f"{name}_reference.wav", reference, 16000, subtype="FLOAT")
    for variant in variants:
        sf.write(root / f"{name}_separated_{variant}.wav", separated, 16000, subtype="FLOAT")
    return mixture_file


def results_in(root: Path) -> list:
    """Parse only adjacent result records, validating their persisted schema."""
    return [parse_result(path.read_text()) for path in sorted(root.rglob("*_results_*.json"))]


@pytest.mark.parametrize("channels", [1, 2])
def test_cli_loads_and_scores_triple_without_enrollment(tmp_path, core_runtime, channels, caplog) -> None:
    """The whole pipeline preserves T/R assignment and valid target-only results."""
    write_triple(tmp_path, channels=channels)
    assert main(["--input_dir", str(tmp_path), "--metrics", "core", "--overwrite"]) == 0
    assert core_runtime.loads == {"vad": 1, "si_sdr": 1, "stoi": 1}
    (record,) = results_in(tmp_path)
    assert record.inference_hash == "config_with_suffix"
    assert record.output_channels == (("T",) if channels == 1 else ("T", "R"))
    assert record.sources.mixture.native_sample_rate == 16000
    assert record.sources.separated.native_channels == channels
    assert record.sources.reference.sha256
    assert record.configuration.parameters["protocol_scope"] == "partial"
    assert "partial protocol evaluation" in caplog.text
    assert not (tmp_path / "call_name_enrollment.wav").exists()
    target = record.channels["T"]
    assert target.metrics["si_sdri"].interval_results[0].interval == Interval(0, 10000)
    (overlap,) = target.metrics["overlap_si_sdri"].interval_results
    assert overlap.interval == Interval(4000, 12000)
    assert overlap.status == "scored"
    assert record.configuration.parameters["si_sdr"]["min_active_samples"] == OVERLAP_MIN_ACTIVE_SAMPLES
    assert record.configuration.parameters["stoi"]["min_active_samples"] == UTTERANCE_MIN_ACTIVE_SAMPLES
    assert target.activity.counts.tp == 6
    for _family, reference, estimate in core_runtime.scores:
        assert reference.dtype == estimate.dtype == np.float32
        assert reference.shape == estimate.shape
        expected = (3, 5) if round(float(reference[0])) == 1 else (4, 5)
        assert round(float(estimate[0])) in expected
    for channel in record.output_channels:
        for metric in ("si_sdri", "overlap_si_sdri", "stoii"):
            for score in record.channels[channel].metrics[metric].interval_results:
                assert score.value == pytest.approx(score.output_score - score.input_score)
    (summary_file,) = tmp_path.glob("summary_*.json")
    summary = json.loads(summary_file.read_text())
    assert summary["recordings"]["total"] == 1
    assert summary["channels"]["T"]["metrics"]["stoi"]["coverage"]["scored"] == 1
    (csv_file,) = tmp_path.glob("metrics_*.csv")
    with csv_file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["T_stoi_status"] == "enabled"
    assert rows[0]["T_activity_tp"] == "6"
    recording_counts = (
        "candidate_recordings",
        "scored_recordings",
        "no_candidate_recordings",
        "excluded_due_to_errors",
        "partially_failed_recordings",
        "empty_reference_recordings",
    )
    assert not any(column.endswith(recording_counts) for column in rows[0])
    assert "T_activity_candidate_frames" in rows[0]
    assert "T_stoi_candidates" in rows[0]


def test_cli_reuses_reference_baselines_and_cached_results(tmp_path, core_runtime) -> None:
    """Reference VAD/baselines stay local to a mixture and cached reruns do no scoring."""
    write_triple(tmp_path, variants=("one", "two"))
    args = ["--input_dir", str(tmp_path), "--metrics", "core"]
    assert main(args) == 0
    assert core_runtime.loads == {"vad": 1, "si_sdr": 1, "stoi": 1}
    assert core_runtime.vad_calls == [1, 2, 3, 4, 3, 4]
    # Two channels, SI-SDR utterance + overlap and STOI utterance: six baselines.
    baselines = [call for call in core_runtime.scores if round(float(call[2][0])) == 5]
    assert len(baselines) == 6
    assert sorted({len(call[1]) for call in baselines}) == [8000, 10000]
    count = len(core_runtime.scores)
    saved = {path: path.read_bytes() for path in tmp_path.glob("*_results_*.json")}
    assert main(args) == 0
    assert len(core_runtime.scores) == count
    assert core_runtime.vad_calls == [1, 2, 3, 4, 3, 4]
    assert all(path.read_bytes() == payload for path, payload in saved.items())
    assert all(json.loads(path.read_text())["recordings"]["reused"] == 1 for path in tmp_path.glob("summary_*.json"))
    assert main([*args, "--overwrite"]) == 0
    assert len(core_runtime.scores) == 2 * count


def test_changed_audio_configuration_and_malformed_results_recompute(tmp_path, core_runtime) -> None:
    """Source bytes and resolved settings both control persisted result reuse."""
    mixture = write_triple(tmp_path)
    args = ["--input_dir", str(tmp_path), "--metrics", "stoi"]
    assert main(args) == 0
    (first,) = results_in(tmp_path)
    count = len(core_runtime.scores)
    sf.write(mixture, np.linspace(5, 6, 16000, dtype=np.float32), 16000, subtype="FLOAT")
    assert main(args) == 0
    assert len(core_runtime.scores) > count
    (second,) = results_in(tmp_path)
    assert second.evaluation_id == first.evaluation_id
    assert second.sources.mixture.sha256 != first.sources.mixture.sha256
    path = result_path(mixture, second.inference_hash, second.evaluation_id)
    path.write_text('{"legacy": true}')
    count = len(core_runtime.scores)
    assert main(args) == 0
    assert len(core_runtime.scores) > count
    assert main(["--input_dir", str(tmp_path), "--metrics", "activity"]) == 0
    assert len(results_in(tmp_path)) == 2


@pytest.mark.parametrize("failure", ["metric", "reference_vad", "output_vad"])
def test_backend_failure_isolation_and_failed_result_retry(tmp_path, core_runtime, failure) -> None:
    """Failures return nonzero, preserve independent outcomes, and cannot be reused."""
    write_triple(tmp_path)
    if failure == "metric":
        core_runtime.metric_failure = True
    else:
        core_runtime.vad_failure = 1 if failure == "reference_vad" else 3
    args = ["--input_dir", str(tmp_path), "--metrics", "core"]
    assert main(args) == 1
    (record,) = results_in(tmp_path)
    if failure == "metric":
        assert record.channels["T"].metrics["si_sdri"].interval_results[0].status == "failed"
        assert record.channels["T"].metrics["stoi"].interval_results[0].status == "scored"
        assert record.channels["R"].metrics["si_sdri"].interval_results[0].status == "scored"
    elif failure == "output_vad":
        assert record.channels["T"].activity.status == "failed"
        assert record.channels["R"].activity.status == "scored"
        assert record.channels["T"].metrics["stoi"].interval_results[0].status == "scored"
    else:
        assert record.status == "failed"
        assert record.channels["T"].activity.status == "failed"
    core_runtime.metric_failure = False
    core_runtime.vad_failure = None
    assert main(args) == 0
    (summary_file,) = tmp_path.glob("summary_*.json")
    assert json.loads(summary_file.read_text())["recordings"]["reused"] == 0


def test_cli_continues_after_invalid_audio(tmp_path, core_runtime, caplog) -> None:
    """A missing reference becomes an invalid result without losing later inputs."""
    write_triple(tmp_path, "a_invalid")
    (tmp_path / "a_invalid_reference.wav").unlink()
    write_triple(tmp_path, "b_valid")
    assert main(["--input_dir", str(tmp_path), "--metrics", "core"]) == 1
    records = results_in(tmp_path)
    assert [record.status for record in records] == ["invalid", "processed"]
    assert records[0].error.path == "a_invalid_reference.wav"
    assert "a_invalid_reference.wav" in caplog.text
    (summary_file,) = tmp_path.glob("summary_*.json")
    summary = json.loads(summary_file.read_text())
    assert summary["recordings"]["invalid"] == summary["recordings"]["processed"] == 1


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("name", ["pesq", "visqol"])
def test_cli_reports_absolute_reference_utterance_scores(tmp_path, core_runtime, channels, name) -> None:
    """Score only the selected family, with matching reference and output bounds."""
    write_triple(tmp_path, channels=channels)
    assert main(["--input_dir", str(tmp_path), "--metrics", name]) == 0
    assert core_runtime.loads == {"vad": 1, name: 1}
    (record,) = results_in(tmp_path)
    assert record.configuration.metrics == (name,)
    assert record.configuration.metric_backend_versions[name] == "test"
    for channel, interval, value in (("T", Interval(0, 10000), 31), ("R", Interval(6000, 16000), 42.825)):
        metric = record.channels[channel].metrics[name]
        if channel not in record.output_channels:
            assert metric.status == "unavailable"
            assert not metric.interval_results
            continue
        (score,) = metric.interval_results
        assert score.interval == interval
        assert score.interval_source == "reference_utterance"
        assert score.value == pytest.approx(value, abs=0.001)
        assert score.input_score is score.output_score is None
    assert len(core_runtime.scores) == channels
    (summary_file,) = tmp_path.glob("summary_*.json")
    summary = json.loads(summary_file.read_text())
    assert summary["channels"]["T"]["metrics"][name]["distribution"]["mean"] == 31
    (csv_file,) = tmp_path.glob("metrics_*.csv")
    with csv_file.open(newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert row[f"T_{name}_mean"] == "31.0"


def test_visqol_model_digest_controls_result_reuse(tmp_path, core_runtime) -> None:
    """The same local model reuses results and different model bytes change the evaluation ID."""
    write_triple(tmp_path, channels=1)
    args = ["--input_dir", str(tmp_path), "--metrics", "visqol"]
    assert main(args) == main(args) == 0
    assert len(core_runtime.scores) == 1
    core_runtime.visqol_model_digest = "model-b"
    assert main(args) == 0
    assert len(core_runtime.scores) == 2
    records = results_in(tmp_path)
    assert len({record.evaluation_id for record in records}) == 2
    assert {record.configuration.model_digests["visqol_speech.tflite"] for record in records} == {"model-a", "model-b"}


@pytest.mark.parametrize("channels", [1, 2])
def test_cli_dnsmos_uses_separated_utterance_bounds(tmp_path, core_runtime, channels) -> None:
    """Separated VAD independently determines the waveform slices and report bounds."""
    write_triple(tmp_path, channels=channels)
    core_runtime.separated_timing = {3: (2100, 10100), 4: (1000, 10000)}
    assert main(["--input_dir", str(tmp_path), "--metrics", "dnsmos_p808"]) == 0
    assert core_runtime.loads == {"vad": 1, "dnsmos_p808": 1}
    assert not core_runtime.scores
    (record,) = results_in(tmp_path)
    assert record.configuration.metric_backend_versions["onnxruntime"] == "test"
    assert record.configuration.model_digests.items() >= core_runtime.dnsmos_model_digests.items()
    separation = tmp_path / record.sources.separated.path
    waveform, _ = sf.read(separation, dtype="float32", always_2d=True)
    for index, (channel, (start, end)) in enumerate(
        zip(("T", "R"), core_runtime.separated_timing.values(), strict=True)
    ):
        result = record.channels[channel].metrics["dnsmos_p808"]
        if index >= channels:
            assert result.status == "unavailable"
            assert result.reason == "missing_output_channel"
            continue
        assert result.status == "enabled"
        (score,) = result.interval_results
        assert score.interval == Interval(start, end)
        assert score.interval_source == "separated_utterance"
        assert score.value == float(waveform[start, index])
        assert score.input_score is score.output_score is None
        np.testing.assert_array_equal(core_runtime.dnsmos_scores[index], waveform[start:end, index])
    assert len(core_runtime.dnsmos_scores) == channels
    (summary_file,) = tmp_path.glob("summary_*.json")
    summary = json.loads(summary_file.read_text())
    assert summary["channels"]["T"]["metrics"]["dnsmos_p808"]["coverage"]["scored"] == 1
    (csv_file,) = tmp_path.glob("metrics_*.csv")
    with csv_file.open(newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert float(row["T_dnsmos_p808_mean"]) == float(waveform[2100, 0])


@pytest.mark.parametrize("failing_identifier", [1, 3])
def test_cli_dnsmos_preserves_scores_when_one_vad_fails(tmp_path, core_runtime, failing_identifier) -> None:
    """Reference VAD does not gate DNSMOS and separated VAD failures affect their own channel."""
    write_triple(tmp_path)
    core_runtime.vad_failure = failing_identifier
    assert main(["--input_dir", str(tmp_path), "--metrics", "dnsmos_p808"]) == 1
    (record,) = results_in(tmp_path)
    target = record.channels["T"].metrics["dnsmos_p808"]
    if failing_identifier == 1:
        assert target.interval_results[0].status == "scored"
    else:
        assert target.status == "failed"
        assert target.reason == "separated_vad_error"
    assert record.channels["R"].metrics["dnsmos_p808"].interval_results[0].status == "scored"


def test_dnsmos_companion_digest_controls_result_reuse(tmp_path, core_runtime) -> None:
    """A changed companion model invalidates cached DNSMOS scores."""
    write_triple(tmp_path, channels=1)
    args = ["--input_dir", str(tmp_path), "--metrics", "dnsmos_p808"]
    assert main(args) == main(args) == 0
    assert len(core_runtime.dnsmos_scores) == 1
    core_runtime.dnsmos_model_digests["dnsmos/sig_bak_ovr.onnx"] = "companion-b"
    assert main(args) == 0
    assert len(core_runtime.dnsmos_scores) == 2
    assert len({record.evaluation_id for record in results_in(tmp_path)}) == 2


@pytest.mark.parametrize(("metric", "vad_identifier"), [("visqol", 1), ("dnsmos_p808", 3)])
def test_cli_checks_detected_activity_before_scoring(tmp_path, core_runtime, metric, vad_identifier, caplog) -> None:
    """Merged gaps do not count toward the minimum, and the exact boundary qualifies."""
    write_triple(tmp_path, channels=1, sample_count=64000)
    args = ["--input_dir", str(tmp_path), "--metrics", metric]
    core_runtime.vad_intervals[vad_identifier] = (Interval(0, 24000), Interval(32000, 55999))
    core_runtime.metric_parameters[metric] = {"min_active_samples": 48000}
    assert main(args) == 0
    (record,) = results_in(tmp_path)
    (candidate,) = record.channels["T"].metrics[metric].interval_results
    assert candidate.interval == Interval(0, 55999)
    assert (candidate.status, candidate.reason) == ("ineligible", "insufficient_activity")
    assert not core_runtime.scores and not core_runtime.dnsmos_scores
    assert record.configuration.parameters[metric]["min_active_samples"] == 48000
    assert "No eligible intervals for inference hash" in caplog.text
    (summary_file,) = tmp_path.glob("summary_*.json")
    measurement = json.loads(summary_file.read_text())["channels"]["T"]["metrics"][metric]
    assert measurement["coverage"]["eligible"] == measurement["coverage"]["scored"] == 0
    assert measurement["distribution"]["mean"] is None

    core_runtime.vad_intervals[vad_identifier] = (Interval(0, 24000), Interval(32000, 56000))
    assert main([*args, "--overwrite"]) == 0
    (record,) = results_in(tmp_path)
    (candidate,) = record.channels["T"].metrics[metric].interval_results
    assert candidate.interval == Interval(0, 56000)
    assert candidate.status == "scored"
    scored_waveform = core_runtime.scores[0][1] if metric == "visqol" else core_runtime.dnsmos_scores[0]
    assert scored_waveform.size == 56000

    core_runtime.metric_parameters[metric]["min_active_samples"] = 48001
    assert main(args) == 0
    records = results_in(tmp_path)
    assert len({result.evaluation_id for result in records}) == 2
    stricter = next(result for result in records if result.evaluation_id != record.evaluation_id)
    (candidate,) = stricter.channels["T"].metrics[metric].interval_results
    assert (candidate.status, candidate.reason) == ("ineligible", "insufficient_activity")


@pytest.mark.parametrize("selection", [[], ["--metrics", "all"], ["--metrics", "ter"]])
def test_unknown_ter_model_fails_before_processing(tmp_path, core_runtime, selection, caplog, monkeypatch) -> None:
    """Reject an unknown model name before processing requested ASR metrics."""
    write_triple(tmp_path)
    monkeypatch.setitem(
        sys.modules, "pywhispercpp.constants", SimpleNamespace(AVAILABLE_MODELS=[DEFAULT_ASR_MODEL_NAME])
    )
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", SimpleNamespace(Model=object))
    assert main(["--input_dir", str(tmp_path), "--asr_model_name", "unknown", *selection]) == 1
    assert not core_runtime.loads
    assert "Unsupported --asr_model_name 'unknown'" in caplog.text
    assert not list(tmp_path.glob("*.json"))


@pytest.fixture
def asr_runtime(core_runtime, monkeypatch):
    """Inject a deterministic full-channel adapter at the pipeline's preflight boundary."""
    state = SimpleNamespace(
        references=[], separations=[], scores=[], fail=0, detected_residual="fr", model_digest="whisper-a"
    )

    class FakeWhisperAsr:
        """Make channel assignment, failures, and provenance visible to the CLI tests."""

        def __init__(self, name, language, *, device):
            """Capture Whisper configuration passed to preflight."""
            core_runtime.loads["asr"] += 1
            core_runtime.devices["asr"] = device
            state.model_name = name
            self.language = language
            self.backend_version = "test-whisper"
            self.model_filename = f"ggml-{name}.bin"
            self.model_digest = state.model_digest
            gpu = str(device) == "cuda:0"
            context = {"use_gpu": gpu, "flash_attn": gpu}
            self.parameters = {
                "model": name,
                "language_override": language,
                "model_options": {"context_params": context},
            }
            if gpu:
                context["gpu_device"] = 0
                self.parameters["device"] = str(device)

        def transcribe_reference(self, waveform):
            """Transcribe a reference and resolve its language from the channel marker."""
            marker = round(float(waveform[0]))
            state.references.append((marker, len(waveform)))
            if marker == state.fail:
                raise AsrBackendError("transcription_error: test failure")
            return Transcript("Speech!", "speech", self.language or ("en" if marker == 1 else state.detected_residual))

        def transcribe_separated(self, waveform, language):
            """Transcribe the full estimate in its paired reference language."""
            marker = round(float(waveform[0]))
            state.separations.append((marker, len(waveform), language))
            if marker == state.fail:
                raise AsrBackendError("transcription_error: test failure")
            return Transcript("Speech!", "speech", language)

    class FakeTer:
        """Align transcript pairs independently of the fake recognizer."""

        versions = {"jiwer": "test-jiwer"}
        parameters = {"word_tokenization": "whitespace"}

        def __call__(self, reference, separated):
            """Return alignment counts and retain each comparison for assertions."""
            assert separated == reference
            token_type = "character" if reference.language in CHARACTER_TOKEN_LANGUAGES else "word"
            token_count = 6 if token_type == "character" else 1
            state.scores.append((token_type, reference.language))
            counts = TokenCounts(0, 0, 0, token_count, token_type, reference.language)
            return TokenErrorResult("scored", counts)

    monkeypatch.setattr(pipeline, "WhisperAsr", FakeWhisperAsr)
    monkeypatch.setattr(pipeline, "Ter", FakeTer)
    return state


def test_full_protocol_selection_reports_and_reuse(tmp_path, core_runtime, asr_runtime) -> None:
    """Score every family and pool only the separations reached by each dataset filter."""
    primary, secondary = "primary_with_suffix", "secondary"
    callfriend = write_triple(
        tmp_path / "CallFriend_eng" / "call" / "target_channel_0", variants=(primary, secondary), sample_count=64000
    )
    mono_output = callfriend.with_name(f"{callfriend.stem}_separated_{secondary}.wav")
    stereo_samples, rate = sf.read(mono_output, dtype="float32")
    sf.write(mono_output, stereo_samples[:, 0], rate, subtype="FLOAT")
    ami = write_triple(
        tmp_path / "amicorpus_one_vs_all" / "meeting" / "target_channel_0",
        variants=(primary,),
        sample_count=64000,
    )
    ami_output = ami.with_name(f"{ami.stem}_separated_{primary}.wav")
    ami_samples, rate = sf.read(ami_output, dtype="float32")
    sf.write(ami_output, ami_samples + 0.25, rate, subtype="FLOAT")
    core_runtime.vad_intervals = {marker: (Interval(0, 48000),) for marker in (1, 2, 3, 4)}
    core_runtime.metric_parameters = {name: {"min_active_samples": 48000} for name in ("visqol", "dnsmos_p808")}
    core_runtime.speaker_embeddings[4.25] = (0, 1)
    args = ["--input_dir", str(tmp_path), "--speaker_model_path", str(tmp_path / "speaker.onnx")]

    assert main(args) == 0
    assert asr_runtime.model_name == DEFAULT_ASR_MODEL_NAME
    assert core_runtime.loads == dict.fromkeys(
        ("vad", "si_sdr", "stoi", "pesq", "visqol", "dnsmos_p808", "speaker", "asr"), 1
    )
    records = results_in(tmp_path)
    (evaluation_id,) = {record.evaluation_id for record in records}
    assert Counter(record.inference_hash for record in records) == {primary: 2, secondary: 1}
    for record in records:
        assert set(record.configuration.metrics) == set(ALL_METRICS)
        assert record.configuration.parameters["protocol_scope"] == "full"
        for channel_name in record.output_channels:
            channel = record.channels[channel_name]
            assert channel.activity.status == channel.ter.status == "scored"
            assert set(channel.metrics) == set(INTERVAL_METRICS)
            for metric in channel.metrics.values():
                assert [item.status for item in metric.interval_results] == ["scored"]

    def read_reports(inference_hash, *terms):
        """Read the paired summary and recording report for one selection."""
        suffix = f"{inference_hash}_{evaluation_id}_{selection_identity(terms)}"
        summary = json.loads((tmp_path / f"summary_{suffix}.json").read_text())
        with (tmp_path / f"metrics_{suffix}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        return summary, rows

    full, rows = read_reports(primary)
    assert full["recordings"]["processed"] == 2
    assert full["channels"]["R"]["metrics"]["speaker_cosine"]["distribution"]["mean"] == pytest.approx(0.5)
    rows_by_mixture = {row["mixture"]: row for row in rows}
    ami_row = rows_by_mixture[ami.relative_to(tmp_path).as_posix()]
    assert ami_row["T_ter_reference_tokens"] == "1"
    assert ami_row["T_activity_scored_frames"] == "40"
    assert all(None not in row for row in rows)
    other, (mono_row,) = read_reports(secondary)
    assert other["recordings"]["processed"] == other["recordings"]["target_only"] == 1
    assert mono_row["R_status"] == mono_row["R_ter_status"] == "unavailable"
    assert mono_row["R_visqol_mean"] == ""

    all_reports = {path: path.read_bytes() for path in tmp_path.glob("*_all.*")}
    scored_waveforms = len(core_runtime.scores)
    transcriptions = len(asr_runtime.separations)
    for term, mixture, cosine, expected_hashes in (
        ("CALLFRIEND_ENG", callfriend, 1, (primary, secondary)),
        ("amicorpus_one_vs_all", ami, 0, (primary,)),
    ):
        assert main([*args, "--input_filter", term]) == 0
        for inference_hash in expected_hashes:
            summary, (row,) = read_reports(inference_hash, term)
            relative = mixture.relative_to(tmp_path).as_posix()
            assert summary["selection"] == {"filter_terms": [term.lower()], "mixture_paths": [relative]}
            assert summary["recordings"]["total"] == summary["recordings"]["reused"] == 1
            assert row["mixture"] == relative
            if inference_hash == primary:
                measurement = summary["channels"]["R"]["metrics"]["speaker_cosine"]
                assert measurement["distribution"]["mean"] == pytest.approx(cosine)
                assert float(row["R_speaker_cosine_mean"]) == pytest.approx(cosine)
    assert len(list(tmp_path.glob("summary_*.json"))) == len(list(tmp_path.glob("metrics_*.csv"))) == 5
    assert len(core_runtime.scores) == scored_waveforms
    assert len(asr_runtime.separations) == transcriptions
    assert all(path.read_bytes() == payload for path, payload in all_reports.items())

    assert main([*args, "--metrics", "all"]) == 0
    assert read_reports(primary)[0]["recordings"]["reused"] == 2
    assert len(asr_runtime.separations) == transcriptions
    assert main([*args, "--metrics", "core"]) == 0
    core_metrics = {"activity", "si_sdri", "overlap_si_sdri", "stoi", "stoii"}
    core_records = [record for record in results_in(tmp_path) if set(record.configuration.metrics) == core_metrics]
    assert len(core_records) == 3
    assert all(record.configuration.parameters["protocol_scope"] == "partial" for record in core_records)
    assert all(record.channels["T"].metrics["pesq"].status == "disabled" for record in core_records)
    assert len(asr_runtime.separations) == transcriptions

    # Changing one separation recomputes only that result under the same evaluation ID.
    sf.write(ami_output, ami_samples + 0.125, rate, subtype="FLOAT")
    assert main(args) == 0
    assert read_reports(primary)[0]["recordings"]["reused"] == 1
    assert read_reports(secondary)[0]["recordings"]["reused"] == 1
    assert len(asr_runtime.separations) == transcriptions + 2

    # A setting and a model identity each get separate reports and invalidate all results.
    configured_args = [*args, "--asr_language", "en"]
    for model_digest in ("whisper-a", "whisper-b"):
        asr_runtime.model_digest = model_digest
        asr_runtime.separations.clear()
        assert main(configured_args) == 0
        assert len(asr_runtime.separations) == 5
    assert len({record.evaluation_id for record in results_in(tmp_path)}) == 4
    asr_runtime.separations.clear()
    assert main(configured_args) == 0
    assert not asr_runtime.separations
    assert main([*configured_args, "--overwrite"]) == 0
    assert len(asr_runtime.separations) == 5
    assert len({record.evaluation_id for record in results_in(tmp_path)}) == 4


def test_full_cli_scores_asr_independently_of_vad_and_reuses_references(
    tmp_path, core_runtime, asr_runtime, monkeypatch
):
    """Default to all metrics, process complete channels, and scope reference reuse to one mixture."""
    write_triple(tmp_path, name="stereo", variants=("a", "b"), sample_count=32001)
    write_triple(tmp_path, name="mono", channels=1)
    core_runtime.vad_intervals = {1: (), 2: (Interval(100, 700), Interval(2000, 2800)), 3: (), 4: ()}
    speaker_model = tmp_path / "speaker.onnx"
    monkeypatch.setattr(speaker, "cached_speaker_model", lambda: speaker_model)
    args = ["--input_dir", str(tmp_path), "--asr_model_name", "base"]
    assert main(args) == 0
    assert asr_runtime.model_name == "base"
    assert core_runtime.loads["asr"] == 1
    assert Counter(asr_runtime.references) == {(1, 32001): 1, (2, 32001): 1, (1, 16000): 1}
    assert Counter(asr_runtime.separations) == {(3, 32001, "en"): 2, (4, 32001, "fr"): 2, (3, 16000, "en"): 1}
    assert Counter(asr_runtime.scores) == {("word", "en"): 3, ("word", "fr"): 2}
    mono, *stereo = results_in(tmp_path)
    assert mono.channels["R"].ter.status == "unavailable"
    assert mono.channels["R"].reference_active_samples == 1400
    for record in stereo:
        assert set(record.configuration.metrics) == set(ALL_METRICS)
        assert record.configuration.parameters["protocol_scope"] == "full"
        assert record.configuration.asr_backend_version == "test-whisper"
        assert record.configuration.metric_backend_versions["jiwer"] == "test-jiwer"
        assert record.configuration.parameters["ter"] == {"word_tokenization": "whitespace"}
        assert record.configuration.parameters["asr"] == {
            "model": "base",
            "language_override": None,
            "model_options": {"context_params": {"use_gpu": False, "flash_attn": False}},
        }
        assert record.configuration.model_digests["ggml-base.bin"] == asr_runtime.model_digest
        assert record.channels["R"].reference_transcript.language == "fr"
        assert record.channels["R"].reference_active_samples == 1400
        assert record.channels["T"].reference_active_samples == 0
    summary_path = tmp_path / f"summary_a_{stereo[0].evaluation_id}_all.json"
    summary = json.loads(summary_path.read_text())
    assert summary["channels"]["R"]["ter"]["languages"]["fr"]["reference_tokens"] == 1
    assert summary["channels"]["R"]["ter"]["ter"] == 0.0
    assert summary["channels"]["T"]["ter"]["ter"] is None
    csv_path = tmp_path / f"metrics_a_{stereo[0].evaluation_id}_all.csv"
    with csv_path.open(newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert row["R_ter_ter"] == "0.0"
    assert row["R_ter_token_type"] == "word"
    assert row["R_ter_language"] == "fr"
    assert row["R_reference_active_samples"] == "1400"
    assert row["T_ter_ter"] == "0.0"

    asr_runtime.references.clear()
    asr_runtime.separations.clear()
    assert main(args) == 0
    assert not asr_runtime.references and not asr_runtime.separations
    assert json.loads(summary_path.read_text())["recordings"]["reused"] == 1

    assert main([*args, "--asr_language", "fr"]) == 0
    assert len({record.evaluation_id for record in results_in(tmp_path)}) == 2
    assert {language for _, _, language in asr_runtime.separations} == {"fr"}


@pytest.mark.parametrize("override", [None, "zh"])
def test_cli_language_selects_a_single_token_type_per_channel(tmp_path, asr_runtime, override):
    """Apply detection and override to both the decode and single TER alignment."""
    write_triple(tmp_path)
    asr_runtime.detected_residual = "ja"
    language = override or "ja"
    args = ["--input_dir", str(tmp_path), "--metrics", "ter"]
    if override:
        args.extend(("--asr_language", override))
    assert main(args) == 0
    (record,) = results_in(tmp_path)
    residual = record.channels["R"]
    assert residual.reference_transcript.language == language
    assert residual.separated_transcript.language == language
    assert residual.ter.counts == TokenCounts(0, 0, 0, 6, "character", language)
    expected_target = ("character", "zh") if override else ("word", "en")
    assert asr_runtime.scores == [expected_target, ("character", language)]


@pytest.mark.parametrize("failed_marker", [1, 3])
def test_asr_failure_retains_other_scores_and_retries(tmp_path, asr_runtime, failed_marker):
    """Persist failed alignments and retry while keeping the healthy channel and activity."""
    write_triple(tmp_path)
    asr_runtime.fail = failed_marker
    args = ["--input_dir", str(tmp_path), "--metrics", "activity", "ter"]
    assert main(args) == 1
    (record,) = results_in(tmp_path)
    target = record.channels["T"]
    assert target.ter.status == "failed"
    assert (target.reference_transcript is None) == (failed_marker == 1)
    assert record.channels["R"].ter.status == "scored"
    assert target.activity.status == "scored"
    asr_runtime.fail = 0
    assert main(args) == 0
    (record,) = results_in(tmp_path)
    assert record.channels["T"].ter.status == "scored"


def test_speaker_prototypes_use_raw_equal_weights_and_are_scoped_to_each_recording(tmp_path, core_runtime) -> None:
    """Three-second rules, waveform slices, channel assignment, and cache scope work together."""
    first = write_triple(tmp_path, name="first", variants=("a", "b"), sample_count=196004)
    second = write_triple(tmp_path, name="second", sample_count=196004)
    second_reference = second.with_stem("second_reference")
    samples, rate = sf.read(second_reference, dtype="float32")
    samples[0, 0] = 6
    sf.write(second_reference, samples, rate, subtype="FLOAT")
    core_runtime.vad_intervals = {
        1: (Interval(0, 24000), Interval(24001, 48000), Interval(64001, 112001), Interval(128002, 196004)),
        2: (Interval(0, 48000),),
        3: (Interval(0, 20000), Interval(20001, 48001), Interval(64002, 84002), Interval(84003, 112002)),
        4: (Interval(0, 48000),),
        6: (Interval(0, 48000),),
    }
    core_runtime.speaker_embeddings = {
        1.07: (4, 0),
        1.13: (0, 1),
        2: (0, -1),
        3: (-1, 0),
        4: (0, -1),
        6: (-1, 0),
    }
    model = tmp_path / MODEL_NAME
    args = ["--input_dir", str(tmp_path), "--metrics", "speaker_cosine", "--speaker_model_path", str(model)]
    assert main(args) == 0
    assert core_runtime.loads == {"vad": 1, "speaker": 1}
    assert core_runtime.speaker_model_path == model
    assert Counter(core_runtime.speaker_calls) == {
        (1.07, 48000): 1,
        (1.13, 68002): 1,
        (2, 48000): 2,
        (3, 48001): 3,
        (4, 48000): 3,
        (6, 48000): 1,
    }
    records = results_in(tmp_path)
    assert len(records) == 3
    for record in records:
        target = record.channels["T"]
        assert target.prototype.status == "available"
        assert record.channels["R"].metrics["speaker_cosine"].interval_results[0].value == 1.0
        eligible, too_short = target.metrics["speaker_cosine"].interval_results
        assert (eligible.interval, eligible.interval_source, eligible.status) == (
            Interval(0, 48001),
            "separated_utterance",
            "scored",
        )
        assert (too_short.interval, too_short.status, too_short.reason) == (
            Interval(64002, 112002),
            "ineligible",
            "insufficient_activity",
        )
        if record.sources.mixture.path == first.name:
            assert eligible.value == pytest.approx(-4 / np.sqrt(17))
            rejected, *accepted = target.prototype.extractions
            assert (rejected.interval, rejected.status, rejected.reason) == (
                Interval(0, 48000),
                "ineligible",
                "insufficient_activity",
            )
            assert [item.status for item in accepted] == ["scored", "scored"]
        else:
            assert eligible.value == 1.0
        assert record.configuration.model_digests[MODEL_NAME] == "speaker-a"
        assert record.configuration.speaker_backend_version == "test-speaker"
        assert record.configuration.metric_backend_versions["torchaudio"] == "test"
        assert record.configuration.parameters["speaker_cosine"]["min_active_samples"] == 48000

    core_runtime.speaker_calls.clear()
    assert main(args) == 0
    assert not core_runtime.speaker_calls
    core_runtime.speaker_model_digest = "speaker-b"
    assert main(args) == 0
    assert core_runtime.speaker_calls
    assert len({record.evaluation_id for record in results_in(tmp_path)}) == 2


@pytest.mark.parametrize(
    ("failure", "prototype_status", "metric_status", "reason", "exit_code"),
    [
        ("short_reference", "unavailable", "undefined", "no_eligible_reference_utterances", 0),
        ("zero_reference", "unavailable", "undefined", "zero_norm_reference_embedding", 0),
        ("zero_mean", "unavailable", "undefined", "zero_norm_prototype", 0),
        ("reference_backend", "failed", "failed", "reference_embedding_error", 1),
        ("reference_nonfinite", "failed", "failed", "reference_embedding_error", 1),
        ("reference_vad", "failed", "failed", "reference_vad_error", 1),
        ("separated_vad", "available", "failed", "separated_vad_error", 1),
        ("zero_separation", "available", "undefined", "zero_norm_embedding", 0),
        ("separated_backend", "available", "failed", "speaker_backend_error: test failure", 1),
    ],
)
def test_speaker_unavailable_and_failed_outcomes(
    tmp_path, core_runtime, failure, prototype_status, metric_status, reason, exit_code
) -> None:
    """Retain interval outcomes, healthy scores, coverage, and backend retry semantics."""
    write_triple(tmp_path, sample_count=120000)
    core_runtime.vad_intervals = {
        1: (Interval(0, 47999 if failure == "short_reference" else 48000),),
        2: (Interval(0, 48000),),
        3: (Interval(0, 48000), Interval(64001, 112001)),
        4: (Interval(0, 48000),),
    }
    if failure in ("reference_backend", "reference_nonfinite", "zero_mean"):
        core_runtime.vad_intervals[1] += (Interval(64001, 112001),)
        if failure == "zero_mean":
            core_runtime.speaker_embeddings[1.11] = (-1, 0)
        else:
            extraction_reason = (
                "nonfinite_embedding" if failure == "reference_nonfinite" else "speaker_backend_error: test failure"
            )
            core_runtime.speaker_errors[1.11] = ("failed", extraction_reason)
    elif failure in ("reference_vad", "separated_vad"):
        core_runtime.vad_failure = 1 if failure == "reference_vad" else 3
    elif failure in ("zero_reference", "zero_separation"):
        marker = 1 if failure == "zero_reference" else 3
        core_runtime.speaker_errors[marker] = ("undefined", "zero_norm_embedding")
    elif failure == "separated_backend":
        core_runtime.speaker_errors[3] = ("failed", "speaker_backend_error: test failure")

    args = ["--input_dir", str(tmp_path), "--metrics", "speaker_cosine", "stoi", "--speaker_model_path", MODEL_NAME]
    assert main(args) == exit_code
    (record,) = results_in(tmp_path)
    target = record.channels["T"]
    metric = target.metrics["speaker_cosine"]
    assert target.prototype.status == prototype_status
    if failure == "separated_vad":
        assert (metric.status, metric.reason, metric.interval_results) == (metric_status, reason, ())
    else:
        first, second = metric.interval_results
        assert (first.status, first.value, first.reason) == (metric_status, None, reason)
        if prototype_status == "available":
            assert second.value == 1.0
        else:
            assert second.status == metric_status
            assert not any(marker >= 3 and marker < 4 for marker, _ in core_runtime.speaker_calls)
    if failure in ("reference_backend", "reference_nonfinite"):
        assert [item.status for item in target.prototype.extractions] == ["scored", "failed"]
    if failure == "zero_reference":
        assert target.prototype.extractions[0].reason == "zero_norm_embedding"
    assert target.metrics["stoi"].status == ("failed" if failure == "reference_vad" else "enabled")
    assert record.channels["R"].metrics["speaker_cosine"].interval_results[0].value == 1.0

    core_runtime.speaker_calls.clear()
    assert main(args) == exit_code
    assert bool(core_runtime.speaker_calls) == bool(exit_code)


def test_speaker_target_only_preserves_reference_prototype_coverage(tmp_path, core_runtime, monkeypatch) -> None:
    """Target-only audio still has two references and one eligible score population."""
    write_triple(tmp_path, channels=1, sample_count=48000)
    core_runtime.vad_intervals = {marker: (Interval(0, 48000),) for marker in (1, 2, 3)}
    model = tmp_path / MODEL_NAME
    monkeypatch.setattr(speaker, "cached_speaker_model", lambda: model)
    args = ["--input_dir", str(tmp_path), "--metrics", "speaker_cosine"]
    assert main(args) == 0
    assert core_runtime.speaker_model_path == model
    (record,) = results_in(tmp_path)
    residual = record.channels["R"]
    assert residual.prototype.status == "available"
    assert residual.metrics["speaker_cosine"].status == "unavailable"
    assert residual.metrics["speaker_cosine"].interval_results == ()
    (summary_path,) = tmp_path.glob("summary_*.json")
    channels = json.loads(summary_path.read_text())["channels"]
    assert channels["T"]["metrics"]["speaker_cosine"]["distribution"]["mean"] == 1.0
    assert channels["R"]["metrics"]["speaker_cosine"]["coverage"]["candidates"] == 0
    assert channels["R"]["prototype"]["coverage"]["candidates"] == 1


def test_speaker_cache_failure_fails_preflight(tmp_path, core_runtime, monkeypatch, caplog) -> None:
    """A failed cache download stops the run before loading runtimes or writing results."""
    write_triple(tmp_path)

    def fail_cache():
        """Simulate failed model provisioning before loading the extractor."""
        raise RuntimeError("Cannot cache WeSpeaker model")

    monkeypatch.setattr(speaker, "cached_speaker_model", fail_cache)
    assert main(["--input_dir", str(tmp_path), "--metrics", "speaker_cosine"]) == 1
    assert "Cannot cache WeSpeaker model" in caplog.text
    assert not core_runtime.loads
    assert not list(tmp_path.glob("*.json"))


def test_missing_backend_fails_preflight_without_writes(tmp_path, core_runtime, monkeypatch, caplog) -> None:
    """A missing requested runtime prevents partial processing of a run."""
    write_triple(tmp_path)

    def unavailable():
        """Mimic an unavailable optional dependency."""
        raise ImportError("test missing pystoi")

    monkeypatch.setattr(pipeline, "Stoi", unavailable)
    assert main(["--input_dir", str(tmp_path), "--metrics", "core"]) == 1
    assert "preflight failed" in caplog.text
    assert not list(tmp_path.glob("*_results_*.json"))
    assert not list(tmp_path.glob("summary_*.json"))


def test_adapter_requires_minimum_activity_at_preflight(tmp_path, core_runtime, monkeypatch, caplog) -> None:
    """Reject an incomplete adapter definition before preparing VAD or writing reports."""
    write_triple(tmp_path)
    monkeypatch.setattr(pipeline, "Stoi", lambda: SimpleNamespace(parameters={}))
    assert main(["--input_dir", str(tmp_path), "--metrics", "stoi"]) == 1
    assert "stoi adapter must declare min_active_samples" in caplog.text
    assert not core_runtime.loads
    assert not list(tmp_path.glob("*.json"))


def test_empty_selection_and_permutation_rejection(tmp_path, core_runtime, caplog, monkeypatch) -> None:
    """Empty discovery skips backend preflight; permutation still fails argument parsing."""

    def unexpected_preflight(*args, **kwargs):
        """Fail if discovery loads a model without any work."""
        pytest.fail("Evaluation backend loaded for an empty selection")

    monkeypatch.setattr(pipeline, "WhisperAsr", unexpected_preflight)
    monkeypatch.setattr(pipeline, "DnsmosP808", unexpected_preflight)
    monkeypatch.setitem(sys.modules, "torch", None)
    args = ["--input_dir", str(tmp_path)]
    assert main(args) == 0
    assert main([*args, "--gpu", "--metrics", "dnsmos_p808"]) == 0
    assert "No mixture audio files matched the selection" in caplog.text

    mixture = write_triple(tmp_path)
    assert main([*args, "--gpu", "--input_filter", "nonexistent_dataset"]) == 0
    mixture.with_name(f"{mixture.stem}_separated_config_with_suffix.wav").unlink()
    caplog.clear()
    assert main([*args, "--gpu"]) == 0
    assert "No separated audio found beside 1 of 1 selected mixture" in caplog.text
    assert not core_runtime.loads
    assert not list(tmp_path.glob("*.json")) and not list(tmp_path.glob("*.csv"))
    with pytest.raises(SystemExit) as exc:
        main([*args, "--compute_permutation"])
    assert exc.value.code == 2


@pytest.fixture
def fake_cuda(monkeypatch):
    """Expose device discovery without importing PyTorch or touching a GPU."""
    device = MagicMock()
    device.__str__.return_value = "cuda:0"
    device.type = "cuda"
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=Mock(return_value=True)), device=Mock(return_value=device)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def test_cli_cuda_propagates_device_and_reuses_only_its_own_results(tmp_path, core_runtime, fake_cuda) -> None:
    """Both SI-SDR metrics share the resolved device and reports identify the mode."""
    write_triple(tmp_path)
    args = ["--input_dir", str(tmp_path), "--metrics", "si_sdri", "overlap_si_sdri", "stoi"]
    assert main(args) == 0
    fake_cuda.cuda.is_available.assert_not_called()
    fake_cuda.device.assert_not_called()
    assert core_runtime.devices == {"si_sdr": "cpu", "vad": "cpu"}

    assert main([*args, "--gpu"]) == 0
    fake_cuda.cuda.is_available.assert_called_once_with()
    fake_cuda.device.assert_called_once_with("cuda:0")
    assert core_runtime.devices["vad"] is core_runtime.devices["si_sdr"] is fake_cuda.device.return_value
    assert core_runtime.loads == {"vad": 2, "si_sdr": 2, "stoi": 2}
    cpu, cuda = sorted(results_in(tmp_path), key=lambda result: result.configuration.parameters["vad"]["device"])
    assert cpu.configuration.parameters["si_sdr"]["device"] == "cpu"
    assert cuda.configuration.parameters["vad"]["device"] == "cuda:0"
    assert cuda.configuration.parameters["si_sdr"]["device"] == "cuda:0"
    assert cuda.configuration.model_digests == cpu.configuration.model_digests
    assert cuda.evaluation_id != cpu.evaluation_id
    assert cuda.channels == cpu.channels

    core_runtime.vad_calls.clear()
    assert main([*args, "--gpu"]) == 0
    assert not core_runtime.vad_calls
    (summary,) = tmp_path.glob(f"summary_*_{cuda.evaluation_id}_*.json")
    assert json.loads(summary.read_text())["recordings"]["reused"] == 1


def test_full_protocol_reports_use_logical_cuda_settings(tmp_path, core_runtime, asr_runtime, fake_cuda, monkeypatch):
    """Reports keep logical CUDA settings stable and overwrite only the requested evaluation ID."""
    write_triple(tmp_path)
    args = ["--input_dir", str(tmp_path), "--speaker_model_path", str(tmp_path / MODEL_NAME)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert main(args) == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert main([*args, "--gpu"]) == 0

    cpu, cuda = sorted(results_in(tmp_path), key=lambda result: result.configuration.parameters["vad"]["device"])
    assert cpu.configuration.metrics == cuda.configuration.metrics == tuple(sorted(ALL_METRICS))
    assert cpu.configuration.model_digests == cuda.configuration.model_digests
    assert cpu.evaluation_id != cuda.evaluation_id
    settings = cuda.configuration.parameters
    for name in ("vad", "si_sdr", "dnsmos_p808", "speaker_cosine", "asr"):
        assert settings[name]["device"] == "cuda:0"
    for name in ("dnsmos_p808", "speaker_cosine"):
        assert settings[name]["provider"] == "CUDAExecutionProvider"
    assert settings["asr"]["model_options"]["context_params"] == {
        "use_gpu": True,
        "gpu_device": 0,
        "flash_attn": True,
    }

    cpu_reports = {path: path.read_bytes() for path in tmp_path.glob(f"*{cpu.evaluation_id}*")}
    assert len(cpu_reports) == 3
    (cuda_summary,) = tmp_path.glob(f"summary_*_{cuda.evaluation_id}_*.json")
    core_runtime.vad_calls.clear()
    asr_runtime.separations.clear()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-01234567")
    assert main([*args, "--gpu"]) == 0
    assert json.loads(cuda_summary.read_text())["recordings"]["reused"] == 1
    assert not core_runtime.vad_calls
    assert not asr_runtime.separations

    assert main([*args, "--gpu", "--overwrite"]) == 0
    assert json.loads(cuda_summary.read_text())["recordings"]["reused"] == 0
    assert core_runtime.vad_calls
    assert len(asr_runtime.separations) == 2
    assert len(results_in(tmp_path)) == 2
    assert all(path.read_bytes() == content for path, content in cpu_reports.items())


def test_cli_cuda_without_si_sdr_still_initializes_vad(tmp_path, core_runtime, fake_cuda) -> None:
    """Selecting a CPU-only metric still places its shared VAD on CUDA."""
    write_triple(tmp_path)
    assert main(["--input_dir", str(tmp_path), "--metrics", "stoi", "--gpu"]) == 0
    assert core_runtime.loads == {"vad": 1, "stoi": 1}
    assert core_runtime.devices == {"vad": fake_cuda.device.return_value}


def test_cli_cuda_wires_onnx_adapters_and_reports_providers(tmp_path, core_runtime, fake_cuda) -> None:
    """The ONNX metric selections share the resolved device and report their providers."""
    write_triple(tmp_path)
    args = [
        "--input_dir",
        str(tmp_path),
        "--metrics",
        "dnsmos_p808",
        "speaker_cosine",
        "--speaker_model_path",
        str(tmp_path / MODEL_NAME),
    ]
    assert main(args) == 0
    assert core_runtime.devices == dict.fromkeys(("dnsmos_p808", "speaker", "vad"), "cpu")
    assert main([*args, "--gpu"]) == 0
    assert core_runtime.devices == dict.fromkeys(("dnsmos_p808", "speaker", "vad"), fake_cuda.device.return_value)
    cpu, cuda = sorted(results_in(tmp_path), key=lambda result: result.configuration.parameters["vad"]["device"])
    assert cuda.evaluation_id != cpu.evaluation_id
    assert cuda.configuration.model_digests == cpu.configuration.model_digests
    for metric in ("dnsmos_p808", "speaker_cosine"):
        settings = cuda.configuration.parameters[metric]
        assert settings["provider"] == "CUDAExecutionProvider"
        assert settings["device"] == "cuda:0"


def test_cli_missing_onnx_backend_fails_before_writing(tmp_path, core_runtime, fake_cuda, caplog, monkeypatch) -> None:
    """A requested CUDA ONNX backend reports missing runtime setup during preflight."""
    write_triple(tmp_path)
    monkeypatch.setattr(pipeline, "DnsmosP808", DnsmosP808)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert main(["--input_dir", str(tmp_path), "--metrics", "dnsmos_p808", "--gpu"]) == 1
    assert "DNSMOS could not import ONNX Runtime. Install onnxruntime-gpu" in caplog.text
    assert not core_runtime.loads
    assert not list(tmp_path.glob("*.json")) and not list(tmp_path.glob("*.csv"))


def test_cli_cuda_unavailable_before_any_backends(tmp_path, core_runtime, fake_cuda, caplog, monkeypatch) -> None:
    """Fail before initializing any metric backend or writing reports."""
    write_triple(tmp_path)
    asr = Mock(side_effect=AssertionError("Unexpected model initialization"))
    monkeypatch.setattr(pipeline, "WhisperAsr", asr)
    fake_cuda.cuda.is_available.return_value = False
    assert main(["--input_dir", str(tmp_path), "--gpu"]) == 1
    fake_cuda.device.assert_not_called()
    assert not core_runtime.loads
    assert "--gpu requires CUDA-enabled PyTorch and a visible NVIDIA GPU" in caplog.text
    assert not list(tmp_path.glob("*.json")) and not list(tmp_path.glob("*.csv"))


def test_cli_cuda_includes_whisper_in_default_selection(tmp_path, core_runtime, asr_runtime, fake_cuda) -> None:
    """Run full evaluation on CUDA and persist Whisper's device along with scored TER."""
    write_triple(tmp_path)
    args = ["--input_dir", str(tmp_path), "--gpu", "--speaker_model_path", str(tmp_path / MODEL_NAME)]
    assert main(args) == 0
    assert core_runtime.devices["asr"] is core_runtime.devices["vad"] is fake_cuda.device.return_value
    (record,) = results_in(tmp_path)
    assert record.configuration.metrics == tuple(sorted(ALL_METRICS))
    assert record.configuration.parameters["asr"]["device"] == "cuda:0"
    assert record.channels["T"].ter.status == "scored"
    assert record.channels["R"].ter.status == "scored"
    assert record.configuration.model_digests[f"ggml-{DEFAULT_ASR_MODEL_NAME}.bin"] == asr_runtime.model_digest


def test_cli_cuda_rejects_failed_whisper_preflight(tmp_path, core_runtime, fake_cuda, caplog, monkeypatch) -> None:
    """Stop the full evaluation before reports when CUDA Whisper placement fails."""
    write_triple(tmp_path)
    asr = Mock(side_effect=RuntimeError("Whisper TER CUDA initialization failed on cuda:0"))
    monkeypatch.setattr(pipeline, "WhisperAsr", asr)
    assert main(["--input_dir", str(tmp_path), "--gpu"]) == 1
    asr.assert_called_once_with(DEFAULT_ASR_MODEL_NAME, None, device=fake_cuda.device.return_value)
    assert not core_runtime.loads
    assert "Whisper TER CUDA initialization failed on cuda:0" in caplog.text
    assert not list(tmp_path.glob("*.json")) and not list(tmp_path.glob("*.csv"))


def test_cli_cuda_rejects_failed_vad_preflight(tmp_path, core_runtime, fake_cuda, caplog, monkeypatch) -> None:
    """Report a Silero CUDA initialization failure before writing reports."""
    write_triple(tmp_path)
    monkeypatch.setattr(pipeline, "SileroVad", SileroVad)
    monkeypatch.setitem(sys.modules, "silero_vad", None)
    assert main(["--input_dir", str(tmp_path), "--metrics", "activity", "--gpu"]) == 1
    assert "Silero VAD initialization failed on cuda:0. Install the eval extra." in caplog.text
    assert not list(tmp_path.glob("*.json")) and not list(tmp_path.glob("*.csv"))


def test_short_recording_is_invalid_before_vad(tmp_path, core_runtime) -> None:
    """Reject short inputs as recordings before building overlap candidates."""
    write_triple(tmp_path, name="short", sample_count=15999)
    assert main(["--input_dir", str(tmp_path), "--metrics", "overlap_si_sdri"]) == 1
    (record,) = results_in(tmp_path)
    assert record.status == "invalid"
    assert record.error.path == "short.wav"
    assert "at least 1 second" in record.error.reason
    assert record.configuration.parameters["timing"]["min_recording_seconds"] == 1
    assert not core_runtime.vad_calls and not core_runtime.scores


@pytest.mark.parametrize("active_samples", [3199, 3200])
def test_sisdr_overlap_activity_boundary(tmp_path, core_runtime, active_samples) -> None:
    """Keep the ordinary utterance minimum and score overlap from 0.2 seconds."""
    write_triple(tmp_path)
    core_runtime.vad_intervals[2] = (Interval(0, active_samples),)
    assert main(["--input_dir", str(tmp_path), "--metrics", "si_sdri", "overlap_si_sdri"]) == 0
    (record,) = results_in(tmp_path)
    residual = record.channels["R"]
    assert not residual.metrics["si_sdri"].interval_results
    overlap = residual.metrics["overlap_si_sdri"]
    if active_samples == 3200:
        (score,) = overlap.interval_results
        assert score.interval == Interval(0, 8000)
        assert score.status == "scored"
    else:
        assert not overlap.interval_results


def test_silent_outputs_keep_missing_utterance_diagnostics(tmp_path, core_runtime) -> None:
    """Missing speech is measured on reference intervals independently of output VAD."""
    write_triple(tmp_path)
    sf.write(tmp_path / "call_name_separated_config_with_suffix.wav", np.zeros(16000), 16000, subtype="FLOAT")
    assert main(["--input_dir", str(tmp_path), "--metrics", "activity"]) == 0
    (record,) = results_in(tmp_path)
    target = record.channels["T"]
    assert target.separated_vad == ()
    assert target.separated_missing_utterances == (Interval(0, 10000),)
    assert target.activity.counts.fn == 6
    assert target.metrics["si_sdri"].status == "disabled"


def test_no_speech_and_all_invalid_reports(tmp_path, core_runtime, caplog) -> None:
    """Known inference IDs retain zero-count reports for empty candidate populations."""
    write_triple(tmp_path)
    for path in tmp_path.glob("*.wav"):
        samples = np.zeros((16000, 2)) if "reference" in path.name else np.zeros(16000)
        sf.write(path, samples, 16000, subtype="FLOAT")
    args = ["--input_dir", str(tmp_path), "--metrics", "core"]
    assert main(args) == 0
    (summary_file,) = tmp_path.glob("summary_*.json")
    summary = json.loads(summary_file.read_text())
    assert summary["channels"]["T"]["metrics"]["si_sdri"]["distribution"]["mean"] is None
    assert summary["channels"]["T"]["activity"]["precision"] is None
    assert "No eligible intervals for inference hash" in caplog.text
    assert not core_runtime.scores
    (record,) = results_in(tmp_path)
    assert record.reference_overlap == ()
    (tmp_path / "call_name_reference.wav").unlink()
    assert main(args) == 1
    summary = json.loads(summary_file.read_text())
    assert summary["recordings"]["invalid"] == 1
    assert summary["recordings"]["processed"] == 0
    assert "No valid audio triples for inference hash config_with_suffix (1 invalid)" in caplog.text
    (csv_file,) = tmp_path.glob("metrics_*.csv")
    with csv_file.open(newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert row["status"] == "invalid"
    assert row["error_path"] == "call_name_reference.wav"
    assert row["T_stoi_scored"] == "0"


def test_ambiguous_outputs_and_missing_directory_fail(tmp_path, core_runtime, caplog) -> None:
    """Do not overwrite a result when two audio formats have the same inference suffix."""
    write_triple(tmp_path)
    values = np.zeros(16000, dtype=np.float32)
    sf.write(tmp_path / "call_name_separated_config_with_suffix.flac", values, 16000)
    assert main(["--input_dir", str(tmp_path), "--metrics", "core"]) == 1
    assert "share an inference suffix" in caplog.text
    assert not list(tmp_path.glob("*_results_*.json"))
    assert main(["--input_dir", str(tmp_path / "missing"), "--metrics", "activity"]) == 1
    (tmp_path / "call_name_separated_config_with_suffix.flac").unlink()
    sf.write(tmp_path / "call_name.flac", values, 16000)
    assert main(["--input_dir", str(tmp_path), "--metrics", "activity"]) == 1
    assert "share a stem" in caplog.text


def test_vad_failure_reason_survives_disabled_activity(tmp_path, core_runtime) -> None:
    """A failed VAD remains diagnosable in interval-only selections and cannot be reused."""
    write_triple(tmp_path)
    core_runtime.vad_failure = 3
    args = ["--input_dir", str(tmp_path), "--metrics", "stoi"]
    assert main(args) == 1
    (record,) = results_in(tmp_path)
    assert record.channels["T"].activity.status == "disabled"
    assert record.channels["T"].separated_vad_error == "test VAD failure"
    assert record.channels["T"].metrics["stoi"].interval_results[0].status == "scored"
    core_runtime.vad_failure = None
    assert main(args) == 0


@pytest.mark.parametrize("failed_identifier", [1, 2])
def test_reference_vad_failure_preserves_independent_populations(tmp_path, core_runtime, failed_identifier) -> None:
    """Failed reference VAD never blocks output VAD or the other reference channel."""
    write_triple(tmp_path, variants=("one", "two"))
    core_runtime.vad_failure = failed_identifier
    assert main(["--input_dir", str(tmp_path), "--metrics", "core"]) == 1
    assert core_runtime.vad_calls == [1, 2, 3, 4, 3, 4]
    failed_channel = "T" if failed_identifier == 1 else "R"
    healthy_channel = "R" if failed_channel == "T" else "T"
    for record in results_in(tmp_path):
        failed = record.channels[failed_channel]
        healthy = record.channels[healthy_channel]
        assert failed.reference_vad_error == "test VAD failure"
        assert failed.reference_active_samples is None
        assert failed.separated_vad_error is None
        assert failed.separated_vad and failed.separated_utterances
        assert failed.reference_utterances == ()
        assert failed.activity.status == "failed"
        assert healthy.activity.status == "scored"
        assert healthy.metrics["stoi"].interval_results[0].status == "scored"
        assert record.reference_overlap is None
        assert record.status == "failed"


def test_metric_selection_resolves_once(tmp_path, core_runtime, monkeypatch) -> None:
    """Pipeline construction owns selection expansion and preflight validation."""
    from unittest.mock import Mock

    write_triple(tmp_path)
    resolve = Mock(wraps=pipeline._resolve_metrics)
    monkeypatch.setattr(pipeline, "_resolve_metrics", resolve)
    assert main(["--input_dir", str(tmp_path), "--metrics", "core"]) == 0
    resolve.assert_called_once_with(["core"])


def test_both_vad_errors_survive_disabled_activity(tmp_path, core_runtime) -> None:
    """Reference and output failures remain distinguishable in the same channel."""
    write_triple(tmp_path)
    core_runtime.vad_failure = (1, 3)
    assert main(["--input_dir", str(tmp_path), "--metrics", "stoi"]) == 1
    (record,) = results_in(tmp_path)
    target = record.channels["T"]
    assert target.reference_vad_error == target.separated_vad_error == "test VAD failure"
    assert target.activity.status == "disabled"
    assert core_runtime.vad_calls == [1, 2, 3, 4]
    assert record.channels["R"].separated_utterances
    assert record.channels["R"].metrics["stoi"].interval_results[0].status == "scored"


@pytest.mark.parametrize(
    ("failures", "utterance_channels", "overlap_available", "activity_channels"),
    [
        ((2,), "T", False, "T"),
        ((1,), "R", False, "R"),
        ((1, 2), "", False, ""),
        ((4,), "TR", True, "T"),
        ((3,), "TR", True, "R"),
        ((3, 4), "TR", True, ""),
        ((2, 4), "T", False, "T"),
        ((1, 3), "R", False, "R"),
        ((1, 2, 3, 4), "", False, ""),
    ],
)
def test_summary_measurement_exclusions_for_vad_failures(
    tmp_path, core_runtime, failures, utterance_channels, overlap_available, activity_channels
) -> None:
    """All nine failure combinations preserve independent participation and exclusions."""
    write_triple(tmp_path)
    core_runtime.vad_failure = failures
    assert main(["--input_dir", str(tmp_path), "--metrics", "core"]) == 1
    (summary_path,) = tmp_path.glob("summary_*.json")
    summary = json.loads(summary_path.read_text())
    (record,) = results_in(tmp_path)
    for channel in ("T", "R"):
        measurements = summary["channels"][channel]
        for metric in ("si_sdri", "stoi", "stoii", "overlap_si_sdri"):
            participates = overlap_available if metric == "overlap_si_sdri" else channel in utterance_channels
            coverage = measurements["metrics"][metric]["recording_coverage"]
            assert coverage["candidate_recordings"] == 1
            assert coverage["scored_recordings"] == int(participates)
            assert coverage["excluded_due_to_errors"] == int(not participates)
            assert coverage["no_candidate_recordings"] == 0
            if not participates:
                reason = "reference_overlap_vad_error" if metric == "overlap_si_sdri" else "reference_vad_error"
                assert coverage["exclusion_reasons"] == {reason: 1}
                assert record.channels[channel].metrics[metric].status == "failed"
        activity = measurements["activity"]["recording_coverage"]
        assert activity["scored_recordings"] == int(channel in activity_channels)
        assert activity["excluded_due_to_errors"] == int(channel not in activity_channels)
    assert core_runtime.vad_calls == [1, 2, 3, 4]
