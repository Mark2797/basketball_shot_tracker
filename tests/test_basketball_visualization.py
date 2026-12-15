"""Contract, time-boundary and actual encoded video regression tests."""

import copy
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from progress_report.basketball_visualization.renderer import (
    ACTIVE, OUTCOME_RGB, PENDING, Composer, digest, frame_count, load_inputs,
    marker_xy, render_video, trigger_index, validate_range, visible_shots,
)
from progress_report.basketball_visualization.cli import execute, parser
from stage2.court_model import template_spec


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class RenderingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.session = self.root / "arbitrary-session"
        self.video = self.root / "source.mp4"
        # Irregular PTS with a nonzero stream origin exercises VFR alignment.
        with av.open(str(self.video), "w") as output:
            stream = output.add_stream("libx264", rate=30)
            stream.width, stream.height = 160, 120
            stream.pix_fmt = "yuv420p"
            stream.options = {"bf": "0"}
            for i, ms in enumerate((2000, 2033, 2083, 2117, 2200, 2250)):
                pixels = np.full((120, 160, 3), (30+i*20, 50, 70), dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts, frame.time_base = ms, Fraction(1, 1000)
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        with av.open(str(self.video)) as source:
            pts = [float(f.time) for f in source.decode(video=0)]
        self.times = [p-pts[0] for p in pts]
        self.meta = {"width": 160, "height": 120, "duration_seconds": .3}
        self.manifest = {"schema_version": "1.0", "source_sha256": digest(self.video),
                         "metadata": self.meta, "shots": [
                             {"shot_id": 7, "release": {"source_timestamp": .08}, "localization_status": "estimated"},
                             {"shot_id": 12, "release": {"source_timestamp": .20}, "localization_status": "uncertain"}]}
        self.manifest_path = self.session / "stage1_output/stage1_manifest.json"
        write(self.manifest_path, self.manifest)
        write(self.session / "stage1_intermediate/run.json", {
            "status": "completed", "source_sha256": self.manifest["source_sha256"], "metadata": self.meta})
        self.records = [{"frame_id": i, "timestamp": t, "person": None, "hoop": None,
                         "ball": {"bbox": None, "predicted_center": [30, 30]}} for i, t in enumerate(self.times)]
        self.tracking_path = self.session / "stage1_intermediate/tracked_detections.json"
        write(self.tracking_path, {"metadata": self.meta, "frames": self.records})
        self.projection = {"schema_version": "1.0", "session": self.session.name,
                           "source_video_sha256": self.manifest["source_sha256"],
                           "source_manifest_sha256": digest(self.manifest_path),
                           "court_model": "custom_reference_half_court_v1",
                           "coordinate_fields": ["court_x_relative", "court_y_relative"],
                           "calibration_status": "reused_h_unvalidated", "shots": [
                               {**s, "court_x_relative": .1, "court_y_relative": .3,
                                "outside_fit_hull": s["shot_id"] == 12} for s in self.manifest["shots"]]}
        self.projection_path = self.session / "stage2_output/runs/any/court_projection.json"
        write(self.projection_path, self.projection)

    def test_vfr_offset_actual_video_and_exclusive_end(self):
        out = self.root / "render"
        render_video(self.video, self.session, self.projection_path, out, .02, .20, layout="tracking")
        report = json.loads((out / "run.json").read_text())
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["frame_count"], 6)
        self.assertEqual([s["shot_id"] for s in report["shots"]], [7])
        self.assertLess(report["shots"][0]["trigger_error_s"], 1/30)
        self.assertTrue(report["verified_source_tracking_pts"])
        self.assertTrue((out / "preview_contact_sheet.jpg").is_file())
        with av.open(str(out / "basketball.mp4")) as source:
            self.assertFalse(source.streams.audio)
            self.assertEqual(len(list(source.decode(video=0))), 6)
        with self.assertRaises(FileExistsError):
            render_video(self.video, self.session, self.projection_path, out)

    def test_empty_crop_and_unrepresentable_last_event(self):
        out = self.root / "empty"
        render_video(self.video, self.session, self.projection_path, out, .1, .19, layout="tracking")
        self.assertEqual(json.loads((out / "run.json").read_text())["shots"], [])
        out = self.root / "fractional"
        render_video(self.video, self.session, self.projection_path, out, .05, .081, layout="tracking")
        event = json.loads((out / "run.json").read_text())["shots"][0]
        self.assertEqual(event["status"], "after_last_output_frame")

    def test_identity_and_missing_tracking(self):
        bad = copy.deepcopy(self.projection)
        for key in ("source_video_sha256", "source_manifest_sha256"):
            bad[key] = "bad"
            write(self.projection_path, bad)
            with self.assertRaises(ValueError):
                load_inputs(self.video, self.session, self.projection_path)
            bad = copy.deepcopy(self.projection)
        bad["shots"] = bad["shots"][:1]
        write(self.projection_path, bad)
        with self.assertRaisesRegex(ValueError, "every retained"):
            load_inputs(self.video, self.session, self.projection_path)
        self.tracking_path.unlink()
        with self.assertRaisesRegex(ValueError, "Full-video tracking"):
            load_inputs(self.video, self.session, self.projection_path)

    def test_missing_frame_fails_without_publishing_success(self):
        write(self.tracking_path, {"metadata": self.meta, "frames": self.records[:-1]})
        out = self.root / "bad-track"
        with self.assertRaisesRegex(ValueError, "count/PTS"):
            render_video(self.video, self.session, self.projection_path, out, 0, .05, layout="tracking")
        self.assertEqual(json.loads((out / "run.json").read_text())["status"], "failed")

    def test_marker_timing_null_offcanvas_and_no_prediction_box(self):
        spec = template_spec(self.projection["court_model"])
        shot = copy.deepcopy(self.projection["shots"][0])
        self.assertEqual(visible_shots([shot], .079), [])
        self.assertEqual(len(visible_shots([shot], .08)), 1)
        self.assertIsNotNone(marker_xy(shot, spec))
        shot["court_x_relative"] = shot["court_y_relative"] = None
        self.assertIsNone(marker_xy(shot, spec))
        shot["court_x_relative"], shot["court_y_relative"] = 20, 20
        self.assertIsNone(marker_xy(shot, spec))
        composer = Composer(spec, self.projection, self.projection["shots"], 0, .3)
        source = Image.new("RGB", (160, 120), (30, 50, 70))
        before = composer.render(source, self.records[0], 2)
        after = composer.render(source, self.records[0], 3)
        x, y = map(round, marker_xy(self.projection["shots"][0], spec))
        self.assertNotEqual(before.getpixel((x, y)), ACTIVE)
        self.assertEqual(after.getpixel((x, y)), ACTIVE)
        # Predicted center alone must never create an observed-ball annotation.
        self.assertEqual(before.getpixel((232, 410)), (30, 50, 70))

    def test_ranges(self):
        for start, end in ((-1, 2), (0, 0), (0, float("nan")), (float("inf"), None)):
            with self.assertRaises(ValueError):
                validate_range(start, end)
        with self.assertRaises(ValueError):
            validate_range(0, 2, 1)
        self.assertEqual(frame_count(0, 1), 30)
        self.assertEqual(trigger_index(.1, 0), 3)

    def test_outcome_switches_from_pending_at_last_clip_frame(self):
        for shot, projection, reveal in zip(self.manifest["shots"], self.projection["shots"], (.15, .25)):
            shot["last_source_timestamp"] = reveal
            projection["session"] = self.session.name
        write(self.manifest_path, self.manifest)
        self.projection["source_manifest_sha256"] = digest(self.manifest_path)
        write(self.projection_path, self.projection)
        outcomes = self.root / "outcomes.json"
        write(outcomes, {"schema_version": "1.0", "session": self.session.name,
                         "source_manifest_sha256": self.projection["source_manifest_sha256"], "shots": [
                             {"shot_id": shot["shot_id"], "attempt_status": "unreviewed", "outcome": {"label": "make"}}
                             for shot in self.manifest["shots"]]})
        out = self.root / "revealed"
        render_video(self.video, self.session, self.projection_path, out, 0, .19, layout="tracking", outcomes_path=outcomes)
        result = json.loads((out / "run.json").read_bytes())
        self.assertEqual(result["outcomes_sha256"], digest(outcomes))
        self.assertEqual(result["shots"][0]["outcome_output_frame"], 5)
        self.assertTrue((out / "preview_000004.jpg").is_file())
        self.assertTrue((out / "preview_000005.jpg").is_file())

        shot = {**self.projection["shots"][0], "outcome_time_s": .15, "outcome": {"label": "make"}}
        spec = template_spec(self.projection["court_model"])
        composer = Composer(spec, self.projection, [shot], 0, .19, show_outcomes=True)
        source = Image.new("RGB", (160, 120))
        x, y = map(round, marker_xy(shot, spec))
        self.assertEqual(composer.render(source, self.records[0], 4).getpixel((x, y)), PENDING)
        self.assertEqual(composer.render(source, self.records[0], 5).getpixel((x, y - 8)), OUTCOME_RGB["make"])
        cropped = self.root / "pending"
        render_video(self.video, self.session, self.projection_path, cropped, 0, .15,
                     layout="tracking", outcomes_path=outcomes)
        self.assertIsNone(json.loads((cropped / "run.json").read_bytes())["shots"][0]["outcome_output_frame"])

    def dashboard_fixture(self):
        for row in self.records:
            row["person"] = {"bbox": [40, 20, 80, 100]}
            row["hoop"] = {"bbox": [90, 10, 105, 25]}
            row["ball"].update(bbox=[65, 35, 70, 40], status="tracked")
        write(self.tracking_path, {"metadata": self.meta, "frames": self.records})
        self.manifest["configuration"] = {"shot_detection": {
            "geometry_distance_threshold": .03, "shooting_threshold": .5}}
        self.manifest["artifact_sha256"] = {}
        for shot in self.manifest["shots"]:
            shot.update(clip_start_time=0, clip_end_time=.3, clip_frame_count=len(self.records),
                        keyframe={"source_timestamp": self.times[1]}, source="both",
                        frames_path=f"shot_{shot['shot_id']}/frames.json",
                        keyframes_path=f"shot_{shot['shot_id']}/keyframes.json")
            rows = [{**r, "source_frame_id": r["frame_id"], "source_timestamp": r["timestamp"]} for r in self.records]
            fit = {"support": [0, 4], "index": 1, "coefficients": [.1, .2, .3], "delta_bic": 10}
            root = self.manifest_path.parent
            write(root / shot["frames_path"], {"shot_id": shot["shot_id"], "frames": rows})
            write(root / shot["keyframes_path"], {
                "shot_id": shot["shot_id"], "release": shot["release"], "keyframe": shot["keyframe"],
                "release_method": "bbox_change_point", "keyframe_method": "combined_change_point",
                "diagnostics": {"bbox_release": fit, "takeoff": {"combined": fit}}})
            for key in ("frames_path", "keyframes_path"):
                self.manifest["artifact_sha256"][shot[key]] = digest(root / shot[key])
        write(self.manifest_path, self.manifest)
        self.projection["source_manifest_sha256"] = digest(self.manifest_path)
        write(self.projection_path, self.projection)
        write(self.session / "stage1_intermediate/action_timeline.json", {
            "metadata": self.meta, "windows": [
                {"center_time": .05, "MViTv2-S": {"shooting_score": .2}},
                {"center_time": .15, "MViTv2-S": None},
                {"center_time": .25, "MViTv2-S": {"shooting_score": .8}}]})

    def test_dashboard_evidence_and_actual_video(self):
        from progress_report.basketball_visualization.diagnostics import Diagnostics, saved_hinge
        self.dashboard_fixture()
        data = Diagnostics(self.session, self.manifest, self.records, replay_pose=False)
        self.assertEqual(data.current(.08)["shot"]["shot_id"], 7)
        self.assertEqual(data.current(.21)["shot"]["shot_id"], 12)
        self.assertIsNone(data.current(.3))
        self.assertTrue(np.isnan(data.scores[1]))
        self.assertTrue(np.isfinite(data.shots[0]["release_y"]).all())
        self.assertTrue(np.isnan(data.shots[0]["takeoff_y"]).all())
        self.assertIn("fit only", data.shots[0]["takeoff_note"])
        self.assertFalse(data.provenance["pose_replayed"])
        x, y = saved_hinge(np.array([0., 1., 2.]), {
            "support": [0, 2], "index": 1, "coefficients": [2., 3., 4.]})
        np.testing.assert_allclose(y, [-1., 2., 9.])
        out = self.root / "dashboard"
        render_video(self.video, self.session, self.projection_path, out, replay_pose=False)
        report = json.loads((out / "run.json").read_text())
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["layout"], "dashboard")
        self.assertEqual(len(report["diagnostics"]["keyframe_assets"]), 4)
        # Wrist-selected production fits must not be drawn over bbox samples.
        key = self.manifest_path.parent / self.manifest["shots"][0]["keyframes_path"]
        evidence = json.loads(key.read_text())
        evidence["release_method"] = "wrist_change_point"
        evidence["diagnostics"]["wrist_release"] = evidence["diagnostics"]["bbox_release"]
        write(key, evidence)
        self.manifest["artifact_sha256"][self.manifest["shots"][0]["keyframes_path"]] = digest(key)
        wrist = Diagnostics(self.session, self.manifest, self.records, replay_pose=False)
        self.assertTrue(np.isnan(wrist.shots[0]["release_y"]).all())
        self.assertIn("fit only", wrist.shots[0]["release_note"])
        # A changed keyframe file must not silently become new chart evidence.
        key.write_text('{}')
        with self.assertRaisesRegex(ValueError, "changed diagnostic asset"):
            Diagnostics(self.session, self.manifest, self.records, replay_pose=False)

    def test_dashboard_missing_evidence_does_not_publish_output(self):
        out = self.root / "missing-charts"
        with self.assertRaises(FileNotFoundError):
            render_video(self.video, self.session, self.projection_path, out)
        self.assertFalse(out.exists())

    def test_pose_replay_restores_combined_points_without_refitting(self):
        from progress_report.basketball_visualization.diagnostics import Diagnostics, GREEN
        from stage1_pipeline.shot_frame_estimator import CONFIG, CFG, foot_signals
        from PIL import ImageDraw
        self.dashboard_fixture()
        checkpoint = self.root / "pose.pt"
        checkpoint.write_bytes(b"synthetic-checkpoint")
        self.manifest["configuration"]["keyframes"] = {
            "pose_model_sha256": digest(checkpoint),
            "observation_config": CONFIG, "regression_config": CFG}
        for shot in self.manifest["shots"]:
            shot["clip_path"] = f"shot_{shot['shot_id']}/clip.mp4"
            path = self.manifest_path.parent / shot["clip_path"]
            path.write_bytes(b"synthetic-clip")
            self.manifest["artifact_sha256"][shot["clip_path"]] = digest(path)
        poses = []
        for i in range(len(self.records)):
            kp = np.zeros((17, 3))
            kp[[15, 16]] = [[55, 90-i*2, .9], [65, 90-i*2, .9]]
            poses.append(kp.tolist())
        with patch("stage1_pipeline.shot_frame_estimator.ShotFrameEstimator") as cls, \
                patch("progress_report.basketball_visualization.diagnostics.load_pose_model", return_value=(object(), {"test": "mock"})), \
                patch("stage1_pipeline.shot_frame_estimator.pose_inference", return_value=poses) as replay:
            cls.return_value.model_path = checkpoint
            cls.return_value.device = "cpu"
            data = Diagnostics(self.session, self.manifest, self.records, end=.3)
            self.assertEqual(replay.call_count, 2)
        _, _, expected = foot_signals({"records": self.records}, poses, self.meta)
        np.testing.assert_allclose(data.shots[0]["takeoff_y"], expected)
        self.assertTrue(np.isfinite(data.shots[0]["takeoff_y"]).all())
        self.assertNotIn("fit only", data.shots[0]["takeoff_note"])
        self.assertTrue(data.provenance["pose_replayed"])
        self.assertEqual(data.provenance["measurement_counts"]["7"]["pre_takeoff"], len(poses))
        saved = Diagnostics(self.session, self.manifest, self.records, replay_pose=False)
        np.testing.assert_array_equal(data.shots[0]["takeoff_fit"][1], saved.shots[0]["takeoff_fit"][1])
        self.assertEqual(data.shots[0]["shot"]["keyframe"], self.manifest["shots"][0]["keyframe"])
        data.calibration_status = self.projection["calibration_status"]
        texts = []
        original_text = ImageDraw.ImageDraw.text
        def capture(draw, xy, text, *args, **kwargs):
            texts.append(str(text))
            return original_text(draw, xy, text, *args, **kwargs)
        with patch.object(ImageDraw.ImageDraw, "text", capture):
            frame = data.compose(Image.new("RGB", (1920, 1080)), .08, self.records[0])
            data.compose(Image.new("RGB", (1920, 1080)), .21, self.records[0])
        self.assertFalse(any("Kalman" in s for s in texts))
        # Final IDs 7 and 12 are presentation positions 1/2 and 2/2.
        self.assertIn("Shot 1/2", texts)
        self.assertIn("Shot 2/2", texts)
        pixels = np.asarray(frame)[804:1024, 1424:1872]
        self.assertGreater(np.count_nonzero(np.all(pixels == GREEN, axis=2)), 0)
        # Points remain visible when the observations lie exactly on the fit.
        x = np.array([0., .5, 1.])
        plot, _ = Diagnostics.plot("test", "", x, x, (0, 1), fit=(x, x))
        self.assertGreater(np.count_nonzero(np.all(np.asarray(plot) == GREEN, axis=2)), 0)
        self.manifest["configuration"]["keyframes"]["pose_model_sha256"] = "wrong-model"
        with patch("stage1_pipeline.shot_frame_estimator.ShotFrameEstimator") as cls:
            cls.return_value.model_path = checkpoint
            with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                Diagnostics(self.session, self.manifest, self.records)

    def test_default_and_explicit_output_locations(self):
        base_args = ["existing", "--video", str(self.video), "--session", str(self.session),
                     "--projection", str(self.projection_path)]
        with patch("progress_report.basketball_visualization.renderer.render_video") as render:
            execute(parser().parse_args(base_args))
            default_output = render.call_args.args[3]
            self.assertEqual(default_output.parent, Path(__file__).resolve().parents[1] /
                             "progress_report" / "outputs" / self.session.name)
            explicit = self.root / "custom-output"
            execute(parser().parse_args(base_args + ["--output", str(explicit)]))
            self.assertEqual(render.call_args.args[3], explicit.resolve())

    def test_new_mode_stages_and_zero_shots(self):
        args = parser().parse_args(["new", "--video", str(self.video), "--session", str(self.root / "fresh")])
        with patch("stage1_pipeline.stage1_exporter.run_pipeline", return_value={"shots": []}) as stage1, \
                patch("stage2.court_model.project") as stage2:
            self.assertIsNone(execute(args))
            stage1.assert_called_once()
            stage2.assert_not_called()
        with patch("stage1_pipeline.stage1_exporter.run_pipeline", return_value=self.manifest), \
                patch("stage2.court_model.annotate") as annotate, \
                patch("stage2.court_model.project") as project, \
                patch("progress_report.basketball_visualization.renderer.render_video", return_value=self.root) as render:
            execute(args)
            annotate.assert_called_once()
            project.assert_called_once()
            self.assertTrue(str(annotate.call_args.args[1]).startswith(str(args.session / "court_calibration")))
            self.assertEqual(project.call_args.args[2].parent,
                             Path(__file__).resolve().parents[1] / "stage2" /
                             "stage_2_outputs" / args.session.name / "runs")
            render.assert_called_once()
        with patch("stage1_pipeline.stage1_exporter.run_pipeline", return_value=self.manifest), \
                patch("stage2.court_model.annotate", side_effect=KeyboardInterrupt), \
                patch("stage2.court_model.project") as project, \
                patch("progress_report.basketball_visualization.renderer.render_video") as render:
            with self.assertRaises(KeyboardInterrupt):
                execute(args)
            project.assert_not_called()
            render.assert_not_called()

    def test_new_mode_explicit_calibration_sources(self):
        for option in ("--annotation", "--reuse-h"):
            args = parser().parse_args([
                "new", "--video", str(self.video), "--session", str(self.root / "fresh"),
                option, str(self.projection_path)])
            with patch("stage1_pipeline.stage1_exporter.run_pipeline", return_value=self.manifest), \
                    patch("stage2.court_model.annotate") as annotate, \
                    patch("stage2.court_model.project") as project, \
                    patch("progress_report.basketball_visualization.renderer.render_video", return_value=self.root):
                execute(args)
                annotate.assert_not_called()
                if option == "--annotation":
                    self.assertEqual(project.call_args.args[1], self.projection_path)
                    self.assertIsNone(project.call_args.kwargs["reuse_projection"])
                else:
                    self.assertIsNone(project.call_args.args[1])
                    self.assertEqual(project.call_args.kwargs["reuse_projection"], self.projection_path)


if __name__ == "__main__":
    unittest.main()
