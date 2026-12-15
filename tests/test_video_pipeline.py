"""Orchestration and recovery around the production stage interfaces."""

import csv
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from stage1_pipeline.stage1_exporter import sha256
from stage2.court_model import template_spec
from video_pipeline import RUN_INDEX
from video_pipeline.render_progress import render_progress
from video_pipeline.run import main, run_pipeline


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


class PipelineTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.project_root = self.root / "project"
        self.enterContext(patch("video_pipeline.run.PROJECT_ROOT", self.project_root))
        self.video = self.root / "input with spaces.mp4"
        self.video.write_bytes(b"original source")
        self.output = self.root / "practice"
        self.handoff = self.output / "stage1_output"
        self.manifest_path = self.handoff / "stage1_manifest.json"
        self.stage1 = self.output / "stage1_intermediate" / "run.json"

    def saved_stage1(self, shots):
        manifest = {"schema_version": "1.0", "source_sha256": sha256(self.video), "shots": shots}
        write(self.manifest_path, manifest)
        write(self.stage1, {"status": "completed", "source_sha256": manifest["source_sha256"]})
        return manifest

    def test_zero_shots_exports_half_court_without_calibration(self):
        self.output = self.project_root / "final_output" / self.video.stem
        self.manifest_path = self.output / "stage1_output" / "stage1_manifest.json"
        self.stage1 = self.output / "stage1_intermediate" / "run.json"
        with patch("stage1_pipeline.stage1_exporter.run_pipeline", side_effect=lambda *_a, **_kw: self.saved_stage1([])), \
                patch("stage2.auto_court.project_reference") as calibration, redirect_stdout(StringIO()) as stdout:
            main(["--video", str(self.video), "--output", str(self.output.parent), "--camera", "camera_1"])
        data = json.loads((self.output / RUN_INDEX).read_bytes())
        self.assertEqual(data["status"], "no_shots")
        self.assertEqual(data["latest_success"]["calibration_status"], "skipped_no_shots")
        self.assertEqual(data["latest_success"]["final_chart"], f"final_output/{self.video.stem}/court_outcomes.png")
        final_chart = self.project_root / data["latest_success"]["final_chart"]
        self.assertIn(str(final_chart), stdout.getvalue().splitlines())
        report_index = self.output / data["latest_success"]["report"]
        report_chart = report_index.parent / json.loads(report_index.read_bytes())["artifacts"]["chart"]
        self.assertEqual(self.output / data["latest_success"]["chart"], report_chart)
        self.assertEqual(final_chart.read_bytes(), report_chart.read_bytes())
        with (self.output / data["latest_success"]["coordinates"]).open(newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])
        calibration.assert_not_called()
        with self.assertRaisesRegex(ValueError, "no retained shots"):
            render_progress(self.output)

    def test_retry_calibration_uses_existing_predictions_and_handoff(self):
        shots = [{"shot_id": 1, "frames_path": "absent.json", "clip_path": "absent.mp4"}]
        mock_manifest = self.saved_stage1(shots)

        def fail(_handoff, destination, **_kwargs):
            write(destination / "line_validation.json", {"status": "detection_failed"})
            return False

        spec = template_spec("custom")

        def manual(handoff, annotation, destination, *, outcomes_path):
            self.assertEqual(annotation, annotation_file)
            self.assertEqual(handoff, self.handoff)
            self.assertEqual(outcomes_path.read_bytes(), saved_outcomes)
            write(destination / "court_projection.json", {"schema_version": "1.0", "session": self.output.name,
                  "source_manifest_path": str(self.manifest_path), "source_manifest_sha256": sha256(self.manifest_path),
                  "court_model": spec["model"], "coordinate_fields": spec["fields"],
                  "calibration_status": "check_gate_passed", "shots": [
                      {"session": self.output.name, "shot_id": 1, "court_x_relative": .25, "court_y_relative": .42,
                       "localization_status": "estimated"}]})

        with patch("stage1_pipeline.stage1_exporter.validate_stage1_output", return_value=mock_manifest), \
                patch("stage1_pipeline.stage1_exporter.run_pipeline") as stage1:
            with patch("stage2.auto_court.project_reference", side_effect=fail):
                with self.assertRaisesRegex(ValueError, "calibration failed"):
                    run_pipeline(self.video, self.output, camera="camera_1", resume=True)
            index = self.output / RUN_INDEX
            failed = json.loads(index.read_bytes())
            self.assertEqual((failed["status"], failed["phase"]), ("failed", "calibration"))
            self.assertTrue((self.output / failed["calibration_diagnostics"]).is_file())
            saved_outcomes = (self.output / failed["outcomes"]).read_bytes()
            saved_manifest = self.manifest_path.read_bytes()
            annotation_file = self.root / "manual.json"
            write(annotation_file, {})
            with patch("stage2.court_model.project", side_effect=manual):
                run_pipeline(self.video, self.output, annotation=annotation_file, resume=True)
            complete = json.loads(index.read_bytes())
            self.assertEqual(complete["status"], "completed")
            self.assertEqual(complete["latest_success"]["final_chart"], "final_output/practice/court_outcomes.png")
            final_chart = self.project_root / complete["latest_success"]["final_chart"]
            chart_data = final_chart.read_bytes()
            results = json.loads((self.output / complete["latest_success"]["results"]).read_bytes())
            self.assertEqual(complete["latest_success"]["classifier"], "legacy")
            self.assertEqual(results["shots"][0]["outcome"]["label"], "miss")
            self.assertEqual(self.manifest_path.read_bytes(), saved_manifest)
            self.assertTrue((self.output / failed["calibration_diagnostics"]).is_file())
            with patch("stage2.auto_court.project_reference", side_effect=fail):
                with self.assertRaisesRegex(ValueError, "calibration failed"):
                    run_pipeline(self.video, self.output, camera="camera_1", resume=True, classifier="abstain")
            abstain = json.loads((self.output / "stage2" / "shot_outcomes.json").read_bytes())
            self.assertEqual(abstain["shots"][0]["outcome"]["label"], "unknown")
            self.assertEqual(json.loads(index.read_bytes())["latest_success"], complete["latest_success"])
            self.assertEqual(final_chart.read_bytes(), chart_data)
            stage1.assert_not_called()

    def test_refuses_existing_output_or_different_source(self):
        self.saved_stage1([])
        with self.assertRaises(FileExistsError):
            run_pipeline(self.video, self.output)
        self.video.write_bytes(b"different source")
        with self.assertRaisesRegex(ValueError, "Source video does not match"):
            run_pipeline(self.video, self.output, resume=True)
        self.assertFalse((self.output / RUN_INDEX).exists())
