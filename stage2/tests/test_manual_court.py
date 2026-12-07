"""Geometry and Stage 1 handoff checks for manual court projection."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stage2.geometry import estimate, load_handoff, transform
from stage2.legacy.manual_court import plane_image, project_shots


ROOT = Path(__file__).resolve().parents[2]


class ManualCourtTests(unittest.TestCase):
    def test_plan_has_visible_rectangle_and_check_point(self):
        image = plane_image()
        self.assertEqual(image.shape[:2], (700, 1000))
        self.assertEqual(tuple(image[150, 200]), (0, 150, 0))
        self.assertEqual(tuple(image[150, 500]), (0, 100, 220))

    def test_projective_geometry_and_held_out_rejection(self):
        H = np.array([[0.6, 0.03, 30], [0.01, 0.65, 20], [0.00005, 0.00003, 1]])
        source = [[100, 100], [800, 120], [900, 700], [90, 800]]
        fit = list(zip(source, transform(H, source)))
        check_source = [400, 450]
        check = [(check_source, transform(H, [check_source])[0])]
        measured, _, check_error = estimate(fit, check, max_check_error=1)
        np.testing.assert_allclose(transform(measured, [check_source]),
                                   transform(H, [check_source]), atol=1e-3)
        self.assertLess(check_error[0], 1e-3)
        with self.assertRaisesRegex(ValueError, "Check-point error"):
            estimate(fit, [(check_source, [0, 0])], max_check_error=1)

    def test_session_01_shot_selection_and_all_shots(self):
        handoff = ROOT / "outputs/session_01/stage1_output"
        if not handoff.exists():
            self.skipTest("Stage 1 handoff unavailable")
        manifest, image = load_handoff(handoff)
        self.assertEqual(image.shape[:2], (1080, 1920))
        source = [[100, 100], [1600, 100], [1500, 900], [200, 900], [700, 500]]
        # This arbitrary transform tests the data flow, not court accuracy.
        target = [[x * 0.45, y * 0.45] for x, y in source]
        pairs = [{"role": "fit" if i < 4 else "check", "image": a, "plane": b}
                 for i, (a, b) in enumerate(zip(source, target))]
        with tempfile.TemporaryDirectory() as temp:
            annotation = Path(temp) / "test_pairs.json"
            annotation.write_text(json.dumps({
                "session": "session_01", "source_image_size": [1920, 1080],
                "plane_size": [1000, 700], "units": "relative_plan_pixels", "pairs": pairs,
            }))
            project_shots(handoff, annotation, Path(temp) / "one", shot_id=1, max_check_error=1)
            one = json.loads((Path(temp) / "one/court_projection.json").read_text())
            self.assertEqual([row["shot_id"] for row in one["shots"]], [1])
            self.assertEqual(one["shots"][0]["source_time_s"],
                             manifest["shots"][0]["keyframe"]["source_timestamp"])
            self.assertTrue((Path(temp) / "one/shot_frame_point.png").is_file())
            project_shots(handoff, annotation, Path(temp) / "all", max_check_error=1)
            all_shots = json.loads((Path(temp) / "all/court_projection.json").read_text())
            self.assertEqual(len(all_shots["shots"]), 14)
            self.assertTrue((Path(temp) / "all/relative_shot_chart.png").is_file())
            with self.assertRaisesRegex(ValueError, "absent"):
                project_shots(handoff, annotation, Path(temp) / "missing", shot_id=999)


if __name__ == "__main__":
    unittest.main()
