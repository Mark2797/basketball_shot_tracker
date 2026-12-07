"""Checks for the manual half-court template and Stage 1 handoff."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stage2.court_model import (LANDMARKS, SIZE, canvas_point, court_image,
                                load_reusable_h, project, read_pairs)
from stage2.geometry import load_handoff


ROOT = Path(__file__).resolve().parents[2]


class CourtModelTests(unittest.TestCase):
    def test_template_and_synthetic_stage1_projection(self):
        image = court_image()
        self.assertEqual(image.shape[:2], (1000, 1000))
        self.assertEqual(canvas_point(0, 0), [500, 920])
        handoff = ROOT / "outputs/session_01/stage1_output"
        if not handoff.exists():
            self.skipTest("Stage 1 handoff unavailable")
        manifest, _ = load_handoff(handoff)
        pairs = []
        for index, key in enumerate(("1", "2", "3", "4", "5")):
            target = canvas_point(*LANDMARKS[key][1])
            pairs.append({
                "role": "fit" if index < 4 else "check", "landmark": key,
                "image": [target[0] * 1.5 + 100, target[1] * 0.8 + 100],
                "plane": target,
            })
        with tempfile.TemporaryDirectory() as temp:
            annotation = Path(temp) / "annotation.json"
            annotation.write_text(json.dumps({
                "session": "session_01", "source_image_size": [1920, 1080],
                "plane_size": list(SIZE), "model": "assumed_nba_half_court", "pairs": pairs,
            }))
            fit, check, _ = read_pairs(annotation, manifest, "session_01")
            self.assertEqual((len(fit), len(check)), (4, 1))
            project(handoff, annotation, Path(temp) / "project", shot_id=1)
            report = json.loads((Path(temp) / "project/court_projection.json").read_text())
            self.assertEqual(len(report["shots"]), 1)
            self.assertEqual(report["shots"][0]["shot_id"], 1)
            self.assertTrue((Path(temp) / "project/court_chart.png").is_file())
            saved = Path(temp) / "project/court_projection.json"
            reused_dir = Path(temp) / "reused"
            with patch("stage2.court_model.estimate", side_effect=AssertionError("H was refitted")):
                project(handoff, None, reused_dir, shot_id=1, reuse_projection=saved)
            reused = json.loads((reused_dir / "court_projection.json").read_text())
            self.assertEqual(reused["source_to_court_homography"], report["source_to_court_homography"])
            self.assertEqual(reused["calibration_status"], "reused_h_unvalidated")
            self.assertIsNone(reused["check_gate"]["passed"])
            self.assertEqual(reused["held_out_error_court_pixels"], [])
            with self.assertRaisesRegex(ValueError, "same camera group"):
                load_reusable_h(saved, "session_02-2", (1920, 1080))
            with self.assertRaisesRegex(ValueError, "resolution"):
                load_reusable_h(saved, "session_02", (1280, 720))
            pairs[0]["plane"] = [0, 0]
            annotation.write_text(json.dumps({
                "session": "session_01", "source_image_size": [1920, 1080],
                "plane_size": list(SIZE), "model": "assumed_nba_half_court", "pairs": pairs,
            }))
            with self.assertRaisesRegex(ValueError, "Invalid coordinate"):
                read_pairs(annotation, manifest, "session_01")


if __name__ == "__main__":
    unittest.main()
