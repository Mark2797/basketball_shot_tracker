"""Standalone entry point, non-spatial reports and original chart baselines."""
import csv
import hashlib
import json
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from tracker_pipeline.config import camera_profile
from tracker_pipeline.run import main, run_pipeline
from tracker_pipeline.stage2.artifacts import write_new
from tracker_pipeline.stage2.auto_court import project_reference
from tracker_pipeline.stage2.make_miss import predict_handoff
from tracker_pipeline.stage2.outcome_report import export_report


class TrackerTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_cli(self):
        with patch("tracker_pipeline.run.run_pipeline", side_effect=KeyboardInterrupt) as run:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(["--video", "practice.mp4"])
            self.assertEqual(error.exception.code, 130)
            run.assert_called_once_with(video=Path("practice.mp4"), output=Path("outputs"), device="auto")
            for arg in ("camera", "classifier", "annotation", "reference-frame-id", "resume", "skip-render", "model-dir"):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    main(["--video", "practice.mp4", "--" + arg, "1"])
                self.assertEqual(error.exception.code, 2)

    def test_profiles_and_published_charts(self):
        repo = Path(__file__).resolve().parents[1]
        data = json.loads((repo / "evaluation/baseline.json").read_bytes())
        self.assertEqual(len(data["sessions"]), 6)
        for session, baseline in data["sessions"].items():
            self.assertEqual(camera_profile(session), baseline["camera"])
            path = repo / "outputs" / session / "final" / "court_outcomes.png"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), baseline["chart_sha256"])
            results = repo / "evaluation/results" / session
            for artifact in ("court_outcomes_comparison.png", "handdrawn_comparison.png", "evaluation.json"):
                self.assertTrue((results / artifact).is_file())
            report = json.loads((results / "evaluation.json").read_bytes())
            prediction = path.with_name("shot_results.json")
            self.assertEqual(report["prediction_sha256"], hashlib.sha256(prediction.read_bytes()).hexdigest())

    def test_refuse_existing_output(self):
        target = self.root / "practice"
        target.mkdir()
        with patch("tracker_pipeline.stage1.video_processor.VideoProcessor.get_metadata", return_value={}):
            video = self.root / "practice.mp4"
            video.touch()
            with self.assertRaises(FileExistsError):
                run_pipeline(video, self.root)
        self.assertEqual(list(target.iterdir()), [])

    def report(self, shots):
        handoff = self.root / "stage1/shot_detection"
        handoff.mkdir(parents=True)
        cv2.imwrite(str(handoff / "frame.png"), np.zeros((360, 640, 3), np.uint8))
        manifest = dict(schema_version="1.0", source_sha256="test", metadata=dict(width=640, height=360),
                        reference_frame=dict(path="frame.png"), shots=shots)
        write_new(handoff / "stage1_manifest.json", manifest)
        calibration = self.root / "calibration"
        projection = project_reference(handoff, calibration, session="practice", camera="camera_1")
        outcome = self.root / "outcome.json"
        with patch("tracker_pipeline.stage2.make_miss.measure_session",
                   return_value=[dict(through_hoop=True, hoop_change=0.5, net_score=0)] * len(shots)):
            predict_handoff(handoff, outcome, None, session="practice")
        return export_report(projection, self.root / "final", outcome)

    def test_zero_shots(self):
        with patch("tracker_pipeline.stage2.auto_court.detect_markings") as detect:
            result = self.report([])
        detect.assert_not_called()
        self.assertEqual(result["calibration_status"], "skipped_no_shots")
        self.assertIsNone(result["summary"]["fg_percent"])
        self.assertTrue((self.root / "final/court_outcomes.png").is_file())

    def test_calibration_failure_preserves_classification(self):
        result = self.report([dict(shot_id=1, first_source_timestamp=0, last_source_timestamp=2,
                                   keyframe=dict(source_timestamp=0.5), ground_contact_point=[301, 220],
                                   release=dict(source_timestamp=1, source_frame_id=30))])
        self.assertEqual(result["calibration_status"], "failed")
        self.assertEqual(result["summary"]["make"], 1)
        self.assertEqual(result["summary"]["position_not_drawable"], 1)
        self.assertIsNone(result["shots"][0]["court_x_relative"])
        with (self.root / "final/shot_results.csv").open() as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["outcome_label"], "make")
        self.assertEqual(row["last_source_timestamp"], "2")
