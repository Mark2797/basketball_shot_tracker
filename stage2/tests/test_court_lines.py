"""Regression tests for independent validation and the Stage 1 projection handoff."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from stage2.artifacts import ensure_outcomes
from stage2.court_lines import fit_review, reference_hash
from stage2.custom_court import MODEL
from stage2.geometry import transform
from stage2.line_geometry import SEGMENTS, projected_segments, suggest_samples


class CourtLineProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.handoff = Path(self.temp.name) / "synthetic" / "stage1_output"
        self.handoff.mkdir(parents=True)
        self.root = self.handoff.parent / "stage2_output"
        self.fit_names = ("baseline", "left_lane", "right_lane", "free_throw_line")
        self.truth = np.linalg.inv(np.array([[.85, .08, 32], [.034, .71, 55],
                                            [.00008, .00023, 1.]]))
        self.seed = np.linalg.inv(np.array([[.86, .09, 39], [.023, .67, 63],
                                           [.00006, .00020, 1.]]))
        self.size = (960, 740)
        self.image = np.full((self.size[1], self.size[0], 3), 225, np.uint8)
        for curve in projected_segments(self.truth, SEGMENTS).values():
            cv2.polylines(self.image, [np.rint(curve).astype(np.int32)], False, (30, 30, 30), 4)
        # Unrelated markings, including a parallel stripe that can attract
        # samples. Real observations below contain the reviewed centerlines.
        cv2.line(self.image, (30, 360), (930, 700), (0, 200, 235), 6)
        cv2.line(self.image, (90, 205), (840, 207), (30, 30, 30), 4)
        cv2.imwrite(str(self.handoff / "reference_frame.png"), self.image)
        points = transform(np.linalg.inv(self.truth), [[500, 330], [550, 580]])
        self.manifest = {
            "schema_version": "1.0",
            "metadata": {"width": self.size[0], "height": self.size[1]},
            "reference_frame": {"path": "reference_frame.png"},
            "shots": [{"shot_id": i, "ground_contact_point": point,
                       "keyframe": {"source_timestamp": 1.25 * i},
                       "localization_status": "uncertain" if i == 2 else "estimated"}
                      for i, point in enumerate(points.tolist(), 1)],
        }
        self.manifest_path = self.handoff / "stage1_manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.review = {
            "schema_version": "1.0", "session": "synthetic", "model": MODEL,
            "source_image_size": list(self.size),
            "reference_sha256": reference_hash(self.handoff, self.manifest),
            "review_status": "confirmed",
            "seed_source_to_court_homography": self.seed.tolist(),
            "seed_fit_template_points": [],
            "proposals": suggest_samples(self.image, self.seed),
            "observations": {},
        }
        self.assertIn("outer_arc", self.review["proposals"])
        for name in self.fit_names + ("outer_arc",):
            curve = SEGMENTS[name]
            if len(curve) == 2:
                alpha = np.linspace(.08, .92, 12)[:, None]
                template_points = curve[0] * (1 - alpha) + curve[1] * alpha
            else:
                template_points = curve[15:-15:25]
            self.review["observations"][name] = {
                "role": "fit" if name in self.fit_names else "check",
                "image": transform(np.linalg.inv(self.truth), template_points).tolist(),
            }

    def run_fit(self, name):
        annotation = self.handoff.parent / f"{name}.json"
        annotation.write_text(json.dumps(self.review))
        destination = self.root / "runs" / name
        result = fit_review(self.handoff, annotation, destination, max_error=2)
        return result, destination

    def test_recovers_homography_ignores_unconfirmed_distractors_and_exports(self):
        self.review["proposals"]["outer_arc"] = [[90, 205], [330, 206], [620, 207]]
        outcomes = self.root / "shot_outcomes.json"
        ensure_outcomes(outcomes, self.handoff, self.manifest, "synthetic",
                        hashlib.sha256(self.manifest_path.read_bytes()).hexdigest())
        decisions = json.loads(outcomes.read_text())
        decisions["shots"][0]["outcome"]["label"] = "make"
        outcomes.write_text(json.dumps(decisions))
        original = outcomes.read_bytes()

        result, destination = self.run_fit("accepted")
        self.assertEqual(result["status"], "passed", result["reason"])
        self.assertLess(result["refined"]["outer_arc"]["p90_px"], .05)
        self.assertEqual(result["refined"]["outer_arc"]["role"], "check")
        projection = json.loads((destination / "court_projection.json").read_text())
        np.testing.assert_allclose(
            transform(np.asarray(projection["source_to_court_homography"]),
                      [shot["ground_contact_point"] for shot in self.manifest["shots"]]),
            [[500, 330], [550, 580]], atol=.1)
        first, second = projection["shots"]
        self.assertAlmostEqual(first["court_x_relative"], 0, places=4)
        self.assertAlmostEqual(first["court_y_relative"], 230 / 900, places=4)
        self.assertFalse(first["outside_fit_hull"])
        self.assertEqual(second["localization_status"], "uncertain")
        self.assertTrue(second["outside_fit_hull"])
        self.assertEqual(second["source_time_s"], 2.5)
        self.assertEqual(outcomes.read_bytes(), original)
        index = json.loads((destination / "run.json").read_text())
        self.assertEqual((destination / index["artifacts"]["outcomes"]).resolve(), outcomes.resolve())
        self.assertEqual((destination / index["source_manifest_path"]).resolve(), self.manifest_path.resolve())
        self.assertTrue((destination / index["artifacts"]["line_validation_overlay"]).is_file())

    def test_wrong_marking_identity_rejects_and_preserves_only_diagnostics(self):
        wrong_line = self.review["observations"]["outer_arc"]["image"]
        self.review["observations"]["outer_arc"]["image"] = [[x, y + 28] for x, y in wrong_line]
        result, destination = self.run_fit("wrong_arc")
        self.assertEqual(result["status"], "template_or_marking_mismatch")
        self.assertGreater(result["refined"]["outer_arc"]["p90_px"], 2)
        self.assertIn("outer_arc", result["reason"])
        self.assertEqual({path.name for path in destination.iterdir()},
                         {"line_validation.json", "line_validation_overlay.png"})
        self.assertFalse((self.root / "shot_outcomes.json").exists())

    def test_seed_cannot_use_the_held_out_feature(self):
        self.review["seed_fit_template_points"] = [SEGMENTS["outer_arc"][100].tolist()]
        result, destination = self.run_fit("leak")
        self.assertEqual(result["status"], "insufficient_or_invalid_markings")
        self.assertIn("seed landmark", result["reason"])
        self.assertFalse((destination / "court_projection.json").exists())


if __name__ == "__main__":
    unittest.main()
