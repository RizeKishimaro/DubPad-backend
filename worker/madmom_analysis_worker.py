#!/usr/bin/env python3
"""Persistent JSON-lines adapter around the supported madmom-infer API."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import median
from math import gcd


def _emit(message: dict) -> tuple[float, float]:
    started = time.perf_counter()
    sys.stdout.write(json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n")
    encoded_at = time.perf_counter()
    sys.stdout.flush()
    flushed_at = time.perf_counter()
    return (encoded_at - started) * 1000, (flushed_at - encoded_at) * 1000


def meter_candidates_from_env(value: str | None = None) -> tuple[int, ...]:
    """Parse a comma-separated meter set, defaulting to common 3/4 and 4/4."""
    raw = value if value is not None else os.environ.get("MADMOM_BEATS_PER_BAR", "3,4")
    try:
        candidates = tuple(sorted({int(item.strip()) for item in raw.split(",") if item.strip()}))
    except ValueError as error:
        raise ValueError("MADMOM_BEATS_PER_BAR must be comma-separated integers from 2 to 12") from error
    if not candidates or any(candidate < 2 or candidate > 12 for candidate in candidates):
        raise ValueError("MADMOM_BEATS_PER_BAR must contain one or more values from 2 to 12")
    return candidates


def result_payload(
    rows,
    *,
    source_sample_rate: int,
    source_frame_count: int,
    model_load_ms: int,
    inference_ms: int,
    input_stem: str,
    meter_candidates: tuple[int, ...],
) -> dict:
    """Convert DBN (time, beat-number-in-bar) rows to JSON without inventing confidence."""
    if not isinstance(source_sample_rate, int) or source_sample_rate <= 0:
        raise ValueError("source sample rate must be a positive integer")
    if not isinstance(source_frame_count, int) or source_frame_count <= 0:
        raise ValueError("source frame count must be a positive integer")

    def map_event(timestamp: float, beat_number: int) -> dict:
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("madmom-infer returned a non-finite or negative beat time")
        if beat_number < 1:
            raise ValueError("madmom-infer returned an invalid beat number within bar")
        # Match Rust f64::round for nonnegative positions and map absolute times
        # independently, avoiding accumulated rounding at each beat interval.
        sample_position = math.floor(timestamp * source_sample_rate + 0.5)
        if sample_position > source_frame_count:
            raise ValueError("madmom-infer beat position exceeds the source frame count")
        return {
            "time_seconds": timestamp,
            "sample_position": sample_position,
            "beat_number_in_bar": beat_number,
        }

    beats: list[dict] = []
    downbeats: list[dict] = []
    previous = -1.0
    for time_seconds, beat_in_bar in rows:
        timestamp = float(time_seconds)
        beat_number = int(beat_in_bar)
        if timestamp <= previous:
            raise ValueError("madmom-infer returned non-finite, negative, or unordered beat times")
        event = map_event(timestamp, beat_number)
        beats.append(event)
        if beat_number == 1:
            downbeats.append(event.copy())
        previous = timestamp
    intervals = [b["time_seconds"] - a["time_seconds"] for a, b in zip(beats, beats[1:])]
    bpm = 60.0 / median(intervals) if intervals else None
    downbeat_indices = [index for index, beat in enumerate(beats) if beat["beat_number_in_bar"] == 1]
    bar_lengths = [right - left for left, right in zip(downbeat_indices, downbeat_indices[1:])]
    detected_meter = (
        bar_lengths[0]
        if len(bar_lengths) >= 2
        and 2 <= bar_lengths[0] <= 12
        and all(length == bar_lengths[0] for length in bar_lengths)
        else None
    )
    return {
        "bpm": bpm,
        "beats": beats,
        "downbeats": downbeats,
        "input_stem": input_stem,
        "detection_engine": "madmom-infer",
        "engine_version": "0.2.0",
        "model_version": "DOWNBEATS_BLSTM",
        "detected_beats_per_bar": detected_meter,
        "analysis_metadata": {
            "beat_output_semantics": "DBNDownBeatTrackingProcessor decoded beat positions in seconds",
            "downbeat_output_semantics": "madmom-infer beat_number_in_bar == 1; no synthetic downbeats",
            "confidence": "not provided by this inference API",
            "model": "RNNDownBeatProcessor / DOWNBEATS_BLSTM ensemble",
            "model_sample_rate": 44100,
            "input_preprocessing": "adapter decodes WAV, downmixes stereo to mono, normalizes PCM, and polyphase-resamples to 44100 Hz when needed",
            "meter_candidates_beats_per_bar": list(meter_candidates),
            "model_load_ms": model_load_ms,
            "inference_ms": inference_ms,
        },
    }


def run_worker() -> None:
    process_started = time.perf_counter()
    import_started = time.perf_counter()
    try:
        import madmom_infer
        import numpy as np
        from scipy.io import wavfile
        from scipy.signal import resample_poly
        from madmom_infer.features.downbeats import (
            DBNDownBeatTrackingProcessor,
            RNNDownBeatProcessor,
        )
    except Exception as error:
        _emit({"type": "fatal", "error": f"madmom-infer import failed: {error}"})
        raise
    imports_ms = round((time.perf_counter() - import_started) * 1000)

    try:
        meter_candidates = meter_candidates_from_env()
    except Exception as error:
        _emit({"type": "fatal", "error": str(error)})
        raise

    processor_started = time.perf_counter()
    try:
        activation_processor = RNNDownBeatProcessor()
    except Exception as error:
        _emit({"type": "fatal", "error": f"madmom-infer model initialization failed: {error}"})
        raise
    processor_init_ms = round((time.perf_counter() - processor_started) * 1000)
    decoder_started = time.perf_counter()
    try:
        decoder = DBNDownBeatTrackingProcessor(
            beats_per_bar=meter_candidates, fps=100
        )
    except Exception as error:
        _emit({"type": "fatal", "error": f"madmom-infer model initialization failed: {error}"})
        raise
    decoder_init_ms = round((time.perf_counter() - decoder_started) * 1000)
    _emit({
        "type": "ready",
        "engine": "madmom-infer",
        "version": madmom_infer.__version__,
        "startup_ms": round((time.perf_counter() - process_started) * 1000),
        "python_import_ms": imports_ms,
        "activation_processor_init_ms": processor_init_ms,
        "decoder_init_ms": decoder_init_ms,
        "meter_candidates_beats_per_bar": list(meter_candidates),
    })
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("type") == "shutdown":
                break
            if request.get("type") != "analyze":
                raise ValueError("unknown worker request type")
            audio_path = Path(request["path"])
            input_stem = request["input_stem"]
            _emit({"type": "progress", "stage": "WAV_DECODING"})
            started = time.perf_counter()
            source_rate, source = wavfile.read(str(audio_path))
            decode_ms = round((time.perf_counter() - started) * 1000)
            source_channels = 1 if source.ndim == 1 else source.shape[1]
            if int(source_rate) != int(request["sample_rate"]):
                raise ValueError("decoded WAV sample rate differs from validated source metadata")
            if int(source_channels) != int(request["channels"]):
                raise ValueError("decoded WAV channel count differs from validated source metadata")
            if int(source.shape[0]) != int(request["frame_count"]):
                raise ValueError("decoded WAV frame count differs from validated source metadata")
            if source.ndim not in (1, 2) or source.shape[0] == 0:
                raise ValueError("WAV must contain mono or stereo audio frames")
            if source.ndim == 2 and source.shape[1] not in (1, 2):
                raise ValueError("WAV must contain one or two channels")
            if np.issubdtype(source.dtype, np.unsignedinteger):
                info = np.iinfo(source.dtype)
                midpoint = (float(info.max) + 1.0) / 2.0
                waveform = (source.astype(np.float32) - midpoint) / midpoint
            elif np.issubdtype(source.dtype, np.signedinteger):
                info = np.iinfo(source.dtype)
                scale = float(max(abs(info.min), info.max))
                waveform = source.astype(np.float32) / scale
            elif np.issubdtype(source.dtype, np.floating):
                waveform = source.astype(np.float32, copy=False)
                if not np.isfinite(waveform).all():
                    raise ValueError("WAV contains non-finite floating-point samples")
            else:
                raise ValueError(f"unsupported WAV sample dtype: {source.dtype}")
            if waveform.ndim == 2:
                waveform = waveform.mean(axis=1, dtype=np.float32)
            downmix_ms = round((time.perf_counter() - started) * 1000) - decode_ms
            _emit({"type": "progress", "stage": "RESAMPLING"})
            if int(source_rate) != 44100:
                divisor = gcd(int(source_rate), 44100)
                waveform = resample_poly(
                    waveform,
                    44100 // divisor,
                    int(source_rate) // divisor,
                ).astype(np.float32, copy=False)
            resample_ms = round((time.perf_counter() - started) * 1000) - decode_ms - downmix_ms
            _emit({"type": "progress", "stage": "RNN_INFERENCE"})
            started = time.perf_counter()
            activations = activation_processor(waveform)
            feature_inference_ms = round((time.perf_counter() - started) * 1000)
            _emit({"type": "progress", "stage": "DBN_DECODING"})
            started = time.perf_counter()
            rows = decoder(activations)
            decoder_ms = round((time.perf_counter() - started) * 1000)
            _emit({"type": "progress", "stage": "EVENT_SERIALIZATION"})
            started = time.perf_counter()
            payload = result_payload(
                rows,
                source_sample_rate=int(source_rate),
                source_frame_count=int(source.shape[0]),
                model_load_ms=processor_init_ms + decoder_init_ms,
                inference_ms=feature_inference_ms + decoder_ms,
                input_stem=input_stem,
                meter_candidates=meter_candidates,
            )
            payload["analysis_metadata"].update({
                "source_sample_rate": int(source_rate),
                "source_frame_count": int(source.shape[0]),
                "wav_decode_ms": decode_ms,
                "mono_conversion_ms": downmix_ms,
                "resample_to_model_rate_ms": resample_ms,
                "rnn_feature_and_model_ms": feature_inference_ms,
                "dbn_decode_ms": decoder_ms,
                "event_mapping_ms": round((time.perf_counter() - started) * 1000),
            })
            started = time.perf_counter()
            json.dumps({"type": "result", "result": payload}, separators=(",", ":"), allow_nan=False)
            payload["analysis_metadata"]["result_json_encode_ms"] = round((time.perf_counter() - started) * 1000)
            _, output_flush_ms = _emit({"type": "result", "result": payload})
            print(json.dumps({"event": "madmom_worker_timing", "output_flush_ms": output_flush_ms}), file=sys.stderr, flush=True)
        except Exception as error:
            _emit({"type": "error", "error": f"madmom-infer analysis failed: {error}"})


if __name__ == "__main__":
    run_worker()
