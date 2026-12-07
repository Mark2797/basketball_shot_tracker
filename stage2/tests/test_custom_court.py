"""Custom sketch template, legacy compatibility and relative-unit integration."""

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

from stage2 import custom_court
from stage2.court_model import annotate, project, read_pairs, template_spec
from stage2.court_annotator import CourtAnnotationSession
from stage2.compare_court import compare
from stage2.distortion import make_model, write_new


class CustomCourtTests(unittest.TestCase):
    def test_layout_and_ui(self):
        image = custom_court.court_image(False)
        self.assertEqual(image.shape, (1000, 1000, 3))
        x, y = custom_court.canvas_point(*custom_court.relative(329.2, 248.2))
        self.assertLess(int(image[y, x].max()), 100)
        # The removed upper semicircle is blank inside the lane.
        x, y = custom_court.canvas_point(*custom_court.relative(296, 168))
        self.assertGreater(int(image[y, x].min()), 200)
        for key in ("3", "4"):
            p = custom_court.LANDMARKS[key][1]
            self.assertAlmostEqual(abs(p[0]), 47/404)
        self.assertEqual(custom_court.canvas_point(0, 0), [500, 100])
        spec = template_spec("custom")
        state = CourtAnnotationSession(np.zeros((1080, 1920, 3), np.uint8),
                                      spec["image"](), spec["annotation_landmarks"], spec["point"], 4, 1, spec["label"])
        self.assertNotIn("5", state.landmarks)
        self.assertIn("6", state.landmarks)
        x, y, _, _ = state.button_rect(list(state.landmarks).index("10"))
        state.click(x+5, y+5)
        self.assertEqual(state.pending, "10")
        self.assertEqual(state.template_label, "CUSTOM COURT (RELATIVE)")
        self.assertEqual(state.render().shape, (695, 1180, 3))

    def test_relative_projection_distortion_and_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            handoff = root / "synthetic/stage1_output"
            handoff.mkdir(parents=True)
            cv2.imwrite(str(handoff / "reference.png"), np.full((1080, 1920, 3), 240, np.uint8))
            manifest = {"schema_version": "1.0", "metadata": {"width": 1920, "height": 1080},
                        "reference_frame": {"path": "reference.png"},
                        "shots": [{"shot_id": 1, "ground_contact_point": [850, 600],
                                   "localization_status": "uncertain", "keyframe": {"source_timestamp": 2}},
                                  {"shot_id": 2, "ground_contact_point": None,
                                   "localization_status": "unavailable", "keyframe": {"source_timestamp": 3}}]}
            write_new(handoff / "stage1_manifest.json", manifest)
            pairs = []
            for index, key in enumerate(["1", "2", "3", "4", "5", "6"]):
                q = custom_court.canvas_point(*custom_court.LANDMARKS[key][1])
                pairs.append({"role": "fit" if index < 4 else "check", "landmark": key,
                              "image": [q[0]*1.5+100, q[1]*.9+150], "plane": q})
            annotation = root / "court.json"
            payload = {"session": "synthetic", "source_image_size": [1920, 1080],
                       "plane_size": [1000, 1000], "model": custom_court.MODEL, "pairs": pairs}
            # Exercise the actual default annotation route without opening a GUI.
            with patch("stage2.court_annotator.collect_pairs", return_value=pairs) as collector:
                annotated = root / "default_annotation.json"
                annotate(handoff, annotated, check_count=2)
                self.assertEqual(json.loads(annotated.read_text())["model"], custom_court.MODEL)
                self.assertEqual(collector.call_args.args[-1], "CUSTOM COURT (RELATIVE)")
            write_new(annotation, payload)
            project(handoff, annotation, root / "raw")
            outcomes_file = root / "shot_outcomes.json"
            decisions = json.loads(outcomes_file.read_text())
            decisions["shots"][0]["attempt_status"] = "valid"
            decisions["shots"][0]["outcome"].update(label="make", method="manual_review")
            outcomes_file.write_text(json.dumps(decisions))
            saved_decisions = outcomes_file.read_bytes()
            model_path = root / "radial.json"
            write_new(model_path, make_model([1920, 1080], 0, "synthetic"))
            project(handoff, annotation, root / "corrected", distortion_path=model_path)
            self.assertEqual(outcomes_file.read_bytes(), saved_decisions)
            raw = json.loads((root / "raw/court_projection.json").read_text())
            corrected = json.loads((root / "corrected/court_projection.json").read_text())
            index = json.loads((root / "raw/run.json").read_text())
            self.assertEqual(index["shot_count"], 2)
            self.assertEqual(index["source_manifest_sha256"], raw["source_manifest_sha256"])
            outcome_path = (root / "raw" / index["artifacts"]["outcomes"]).resolve()
            self.assertTrue(outcome_path.exists())
            self.assertEqual(json.loads(outcome_path.read_text())["shots"][0]["outcome"]["label"], "make")
            self.assertEqual(raw["schema_version"], "1.0")
            self.assertIn("source_assets", raw["shots"][0])
            self.assertEqual(raw["shots"], corrected["shots"])
            self.assertEqual(raw["court_units"], "relative_court_width")
            row = raw["shots"][0]
            self.assertNotIn("court_x_ft_assumed", row)
            self.assertAlmostEqual(row["court_x_relative"], 0, places=5)
            self.assertAlmostEqual(row["court_y_relative"], 400/900, places=5)
            self.assertIsNone(row["outside_half_court"])
            self.assertIsNone(raw["shots"][1]["court_x_relative"])
            line_report = root / "lines.json"
            write_new(line_report, {"session": "synthetic", "status": "estimated", "candidate_k1": 0,
                                    "lines": [{"label": "L", "role": "check", "raw_rms_px": 0, "corrected_rms_px": 0}]})
            report = compare(root / "raw", root / "corrected", line_report, root / "comparison")
            self.assertEqual(report["shots"][0]["shift_relative_units"], 0)
            self.assertNotIn("shift_ft_assumed", report["shots"][0])
            incompatible = dict(corrected, source_manifest_sha256="different-input-version")
            (root / "corrected/court_projection.json").write_text(json.dumps(incompatible))
            with self.assertRaisesRegex(ValueError, "same Stage 1 manifest"):
                compare(root / "raw", root / "corrected", line_report, root / "mismatched")
            (root / "corrected/court_projection.json").write_text(json.dumps(corrected))
            # Preview bypasses only the check gate; it does not fit check points
            # or change the H derived from the same four fit correspondences.
            bad_payload = json.loads(json.dumps(payload))
            bad_payload["pairs"][-1]["image"][0] += 200
            bad_annotation = root / "bad_check.json"
            write_new(bad_annotation, bad_payload)
            with self.assertRaisesRegex(ValueError, "Check-point error"):
                project(handoff, bad_annotation, root / "rejected")
            self.assertFalse((root / "rejected").exists())
            project(handoff, bad_annotation, root / "preview", preview_only=True)
            preview = json.loads((root / "preview/court_projection.json").read_text())
            self.assertEqual(preview["calibration_status"], "unvalidated_preview")
            self.assertFalse(preview["check_gate"]["enforced"])
            self.assertFalse(preview["check_gate"]["passed"])
            self.assertGreater(max(preview["held_out_error_court_pixels"]), 30)
            np.testing.assert_allclose(preview["source_to_court_homography"], raw["source_to_court_homography"])
            self.assertEqual(preview["shots"][0]["calibration_status"], "unvalidated_preview")
            # Relabeling an old annotation must not silently reinterpret its points.
            payload["model"] = "assumed_nba_half_court"
            annotation.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "Invalid coordinate"):
                read_pairs(annotation, manifest, "synthetic")


if __name__ == "__main__":
    unittest.main()
