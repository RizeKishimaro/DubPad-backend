import importlib.util
import math
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "madmom_analysis_worker",
    Path(__file__).resolve().parents[1] / "worker/madmom_analysis_worker.py",
)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class MadmomWorkerOutputTests(unittest.TestCase):
    def payload(self, rows, sample_rate=48_000, frame_count=144_000):
        return worker.result_payload(
            rows,
            source_sample_rate=sample_rate,
            source_frame_count=frame_count,
            model_load_ms=50,
            inference_ms=100,
            input_stem="drums",
            meter_candidates=(3, 4),
        )

    def test_preserves_actual_beat_phase_and_only_marks_model_downbeats(self):
        result = self.payload([(0.12, 1), (0.62, 2), (1.12, 3), (1.62, 1), (2.12, 2), (2.62, 3)])
        self.assertAlmostEqual(result["bpm"], 120)
        self.assertEqual([b["time_seconds"] for b in result["beats"][:2]], [0.12, 0.62])
        self.assertEqual([b["time_seconds"] for b in result["downbeats"]], [0.12, 1.62])
        self.assertEqual(result["beats"][1]["beat_number_in_bar"], 2)
        self.assertEqual(result["beats"][0]["sample_position"], 5_760)
        self.assertEqual(result["downbeats"][0]["beat_number_in_bar"], 1)
        self.assertNotIn("confidence", result["beats"][0])
        self.assertEqual(result["analysis_metadata"]["meter_candidates_beats_per_bar"], [3, 4])

    def test_empty_and_single_beat_results_do_not_fabricate_bpm_or_downbeats(self):
        empty = self.payload([], frame_count=1)
        single = self.payload([(0.2, 3)], frame_count=10_000)
        self.assertIsNone(empty["bpm"])
        self.assertEqual(empty["downbeats"], [])
        self.assertIsNone(single["bpm"])
        self.assertEqual(single["downbeats"], [])

    def test_reports_meter_only_after_repeated_matching_downbeat_intervals(self):
        result = self.payload([(0.0, 1), (0.5, 2), (1.0, 3), (1.5, 1), (2.0, 2), (2.5, 3), (3.0, 1)])
        self.assertEqual(result["detected_beats_per_bar"], 3)

    def test_maps_absolute_timestamps_to_original_source_frames_at_supported_rates(self):
        for sample_rate in (22_050, 44_100, 48_000):
            with self.subTest(sample_rate=sample_rate):
                rows = [(0.0, 1), (0.000_01, 2), (2.999, 3)]
                result = self.payload(rows, sample_rate, sample_rate * 3)
                self.assertEqual(
                    [event["sample_position"] for event in result["beats"]],
                    [round(time * sample_rate) for time, _ in rows],
                )
                self.assertEqual(result["beats"][0]["sample_position"], 0)
                self.assertEqual(result["beats"][-1]["sample_position"], round(2.999 * sample_rate))
                self.assertEqual(result["downbeats"][0]["beat_number_in_bar"], 1)

    def test_rounding_matches_rust_and_rejects_events_beyond_source_frames(self):
        # Python round() is ties-to-even; Rust f64::round() rounds halves away
        # from zero. Positions must match Rust's persisted-grid validation.
        result = self.payload([(0.000_031_25, 1)], 48_000, 10)
        self.assertEqual(result["beats"][0]["sample_position"], 2)
        with self.assertRaisesRegex(ValueError, "exceeds the source frame count"):
            self.payload([(1.0, 1)], 48_000, 47_999)

    def test_rejects_invalid_or_unordered_timestamps_and_beat_numbers(self):
        for rows in (
            [(math.nan, 1)],
            [(-0.01, 1)],
            [(0.2, 1), (0.2, 2)],
            [(0.2, 0)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.payload(rows)

        with self.assertRaises((TypeError, ValueError)):
            self.payload([(None, 1)])

    def test_meter_candidates_are_configurable_and_preserve_unusual_meters(self):
        self.assertEqual(worker.meter_candidates_from_env("4,3,4"), (3, 4))
        self.assertEqual(worker.meter_candidates_from_env("2,3,4,5,6,7,8,9,10,11,12"), tuple(range(2, 13)))
        self.assertEqual(worker.meter_candidates_from_env("12"), (12,))
        for invalid in ("", "1,4", "13", "3,wat"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                worker.meter_candidates_from_env(invalid)

    def test_metadata_reports_the_actual_decoder_hypotheses(self):
        payload = worker.result_payload(
            [(0.0, 1), (0.5, 2), (1.0, 3)],
            source_sample_rate=48_000,
            source_frame_count=48_000,
            model_load_ms=1,
            inference_ms=2,
            input_stem="drums",
            meter_candidates=(3, 4),
        )
        self.assertEqual(payload["analysis_metadata"]["meter_candidates_beats_per_bar"], [3, 4])


if __name__ == "__main__":
    unittest.main()
