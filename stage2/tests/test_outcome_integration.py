import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2

from stage2.make_miss import measure_shot, observed_outcome, predict_handoff, prediction_raw, session_net_reference
from stage2.outcome_report import OUTCOME_COLORS, TOP, export_report


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class OutcomeReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        manifest = {"schema_version": "1.0", "shots": [{"shot_id": i} for i in range(1, 6)]}
        manifest_path = self.root / "stage1_manifest.json"
        write_json(manifest_path, manifest)
        identity = {"schema_version": "1.0", "session": "session",
                    "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
        self.fields = ["court_x_relative", "court_y_relative"]
        self.projection = {**identity, "source_manifest_path": manifest_path.name, "outcomes_path": "outcomes.json",
                           "calibration_status": "unvalidated_preview", "court_model": "custom_reference_half_court_v1",
                           "coordinate_fields": self.fields, "shots": []}
        self.outcomes = {**identity, "shots": []}
        for i, label in enumerate(("make", "miss", "unknown", "miss", "make"), 1):
            self.projection["shots"].append({"shot_id": i, "session": "session", "localization_status": "estimated",
                                              self.fields[0]: (i - 3) / 6 if i != 4 else None,
                                              self.fields[1]: 0.4 if i != 4 else None,
                                              "outside_fit_hull": i == 1, "outside_template_canvas": False})
            self.outcomes["shots"].append({"shot_id": i, "attempt_status": "invalid" if i == 5 else "unreviewed",
                                            "outcome": {"label": label, "evidence": ["test evidence"]}})
        self.projection_path = self.root / "projection.json"
        self.outcomes_path = self.root / "outcomes.json"
        self.destination = self.root / "report"
        write_json(self.projection_path, self.projection)
        write_json(self.outcomes_path, self.outcomes)

    def test_report_preserves_rows_and_plots_only_drawable_candidates(self):
        index = export_report(self.projection_path, self.destination)
        self.assertTrue(index.is_file())
        output = json.loads((index.parent / "shot_results.json").read_bytes())
        self.assertEqual(output["calibration_status"], "unvalidated_preview")
        self.assertEqual(output["summary"], {"make": 1, "miss": 2, "unknown": 1, "invalid": 1,
                                             "position_not_drawable": 1})
        self.assertTrue(output["shots"][0]["outside_fit_hull"])
        self.assertIsNone(output["shots"][3][self.fields[0]])
        with (index.parent / "shot_results.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["outcome_label"] for row in rows], ["make", "miss", "unknown", "miss", "make"])
        chart = cv2.imread(str(index.parent / "court_outcomes.png"))
        y = TOP + 460
        self.assertEqual(tuple(chart[y, 208]), OUTCOME_COLORS["make"])
        self.assertEqual(tuple(chart[y, 350]), OUTCOME_COLORS["miss"])
        self.assertEqual(tuple(chart[y, 507]), OUTCOME_COLORS["unknown"])
        self.assertNotEqual(tuple(chart[y, 808]), OUTCOME_COLORS["make"])
        with self.assertRaises(FileExistsError):
            export_report(self.projection_path, self.destination)

    def test_incompatible_artifacts_leave_no_report(self):
        for name, change, message in (
                ("outcomes", {"session": "other"}, "Outcomes do not match"),
                ("outcomes", {"source_manifest_sha256": "other"}, "Outcomes do not match"),
                ("outcomes", {"shots": self.outcomes["shots"][:1] * 2}, "duplicate shot ID"),
                ("projection", {"shots": self.projection["shots"][:1] * 2}, "duplicate shot ID"),
                ("projection", {"source_manifest_sha256": "other"}, "Projection does not match")):
            with self.subTest(name=name, message=message):
                write_json(self.outcomes_path, {**self.outcomes, **(change if name == "outcomes" else {})})
                write_json(self.projection_path, {**self.projection, **(change if name == "projection" else {})})
                with self.assertRaisesRegex(ValueError, message):
                    export_report(self.projection_path, self.destination)
                self.assertFalse(self.destination.exists())


class OutcomePredictionTests(unittest.TestCase):
    def test_raw_cache_run_must_match_the_handoff_video(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw_path = root / "raw_detections.json"
            manifest = {"metadata": {"width": 100}, "source_sha256": "expected"}
            write_json(raw_path, {"metadata": manifest["metadata"], "frames": []})
            write_json(root / "run.json", {"source_sha256": "different"})
            with self.assertRaisesRegex(ValueError, "source video hash"):
                prediction_raw(raw_path, manifest)

    def test_no_hoop_in_single_shot_handoff(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            handoff = root / "session" / "stage1_output"
            handoff.mkdir(parents=True)
            shot = {"shot_id": 1, "frames_path": "frames.json", "clip_path": "clip.mp4",
                    "release": {"source_timestamp": 1.0}}
            write_json(handoff / "stage1_manifest.json", {"schema_version": "1.0", "shots": [shot]})
            write_json(handoff / "frames.json", {"shot_id": 1, "frames": [
                {"clip_frame_id": 0, "source_frame_id": 5, "source_timestamp": 1.0, "hoop": None}]})
            path = root / "shot_outcomes.json"
            result = predict_handoff(handoff, path)
            self.assertEqual(result["shots"][0]["outcome"]["label"], "unknown")
            self.assertIsNone(result["prediction"]["session_net_reference"])
            self.assertEqual(result, json.loads(path.read_bytes()))
            with self.assertRaises(FileExistsError):
                predict_handoff(handoff, path)

    def test_truncated_rim_window_is_not_a_negative_vote(self):
        hoop = {"bbox": [20, 20, 35, 30], "raw_bbox": [20, 20, 35, 30]}
        frames = [{"clip_frame_id": i, "source_frame_id": i, "source_timestamp": i / 10, "hoop": hoop,
                   "ball": {"bbox": [24, y, 30, y + 4]}}
                  for i, y in enumerate((4, 9, 14, 18, 21))]
        measures = measure_shot({"release": {"source_timestamp": .1}}, frames, {}, Path("missing.mp4"),
                                require_full_window=True)
        self.assertEqual(measures, {"through_hoop": None, "hoop_change": None, "net_score": None})
        frames.append({"clip_frame_id": 5, "source_frame_id": 5, "source_timestamp": 2.0, "hoop": hoop})
        measures = measure_shot({"release": {"source_timestamp": .1}}, frames, {}, Path("missing.mp4"),
                                require_full_window=True)
        self.assertIsNone(measures["through_hoop"])

    def test_two_observed_votes_and_session_reference(self):
        row = {"through_hoop": True, "hoop_change": None, "net_score": 3.1}
        self.assertIsNone(session_net_reference([row]))
        self.assertIsNone(session_net_reference([row, row]))
        self.assertEqual(session_net_reference([row, {**row, "net_score": .9}]), 2.0)
        self.assertEqual(observed_outcome(row, 2.0)["label"], "make")
        self.assertEqual(observed_outcome(row, None)["label"], "unknown")
        self.assertEqual(observed_outcome({**row, "through_hoop": False}, 2.0)["label"], "unknown")
        self.assertEqual(observed_outcome({**row, "through_hoop": False, "hoop_change": .02}, None)["label"], "miss")
