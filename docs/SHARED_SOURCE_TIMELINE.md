# DubPad shared source-timeline contract

This is a breaking-change contract for DubPad Web and DubPad Backend.

## Invariants

1. The uploaded original is the sole source-time authority. Its integer frame count and sample rate define the project timeline.
2. Drum analysis runs on the complete, original-aligned drums stem. No musical chunk/section may be created, finalized, or exposed as an arrangement clip until the whole-song drum analysis has succeeded.
3. Every stem uses the same source origin (sample 0), source sample rate, and source frame count. For a source range `[startSample, endSample)`, every stem must expose exactly `endSample - startSample` frames.
4. Wall-clock processing time, network delay, audio-device latency, Demucs segment overlap, and decoder rounding are never added to clip/timeline timestamps.
5. Model context overlap is permitted only as an inference input. It is removed by slicing with integer source-frame boundaries before the result enters the arrangement.
6. All final section boundaries are represented as half-open integer sample ranges. Seconds are derived as `sample / sampleRate`; never round seconds independently for adjacent sections.
7. The browser transport is anchored to AudioContext time plus an integer source-frame anchor. Every scheduled clip derives its source frame from that same clock. Late network/decode completion rebases from the current shared clock; it does not shift the clip.
8. A section is published only after every required stem for that exact source range has passed metadata and contiguous-range validation.

## Required pipeline

`ORIGINAL_VALIDATED -> FULL_TRACK_DEMucs -> STEMS_VALIDATED -> DRUM_ANALYSIS_RUNNING -> DRUM_ANALYSIS_SUCCEEDED -> MASTER_SCHEDULE_BUILT -> STEMS_CUT_ON_MASTER_SAMPLES -> PROJECT_COMMITTED -> WEB_PLAYBACK`

The event contract must distinguish inference completion from arrangement readiness. A per-stem output event is not permission to expose an incomplete arrangement section. The final `analysis.completed`/project-ready event is emitted only after the master drum grid and all synchronized stem assets are committed.

## Track 09 regression requirements

Run the same assertions over every stem and every output section (not just track 09):

- all stems have equal frame counts, sample rates, and channel counts;
- all section boundaries satisfy `startTime === startSample / sampleRate` and `endTime === endSample / sampleRate`;
- ordered sections are contiguous: `previous.endSample === next.startSample`;
- every section is sliced from the same absolute source range for drums, bass, other, and vocals;
- first and last source impulses remain at the same absolute sample in each stem;
- playback starts each related stem from the same arrangement frame and advances at 1x;
- pause, resume, seek, loop wrap, late segment delivery, and switching projects cannot introduce a per-stem offset;
- missing, duplicated, overlapping, out-of-order, or stale-generation segments fail closed instead of producing a playable but misaligned clip.

## Breaking API/schema expectations

- Source positions and segment positions are integer frames, not milliseconds.
- Duration fields are derived display values only.
- Backend manifests must carry `source_sample_start`, `source_sample_end`, `sample_rate`, `channels`, and `frame_count` for each stem.
- Web clients must validate the manifest before registering clips.
- No hidden timing compensation constants or per-stem offset heuristics are allowed.
