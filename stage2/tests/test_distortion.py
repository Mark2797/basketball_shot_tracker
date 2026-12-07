"""Synthetic geometry tests; these do not establish accuracy on the gym footage."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from stage2.court_model import LANDMARKS, SIZE, canvas_point, project, read_pairs
from stage2.compare_court import compare
from stage2.distortion import (estimate_lines, make_model, read_lines, read_model,
                               undistort_points, validate_lines_payload, write_new)
from stage2.geometry import estimate, transform


def distorted(points, k1):
    p = np.asarray(points, float)
    center = np.array([960, 540])
    n = (p - center) / 1920
    return (n * (1 + k1 * np.sum(n*n, axis=1)[:, None]) * 1920 + center).tolist()


def line_fixture(k1=.16):
    segments = [([100, 180], [1740, 200]), ([140, 860], [1700, 900]),
                ([210, 110], [340, 940]), ([1450, 100], [1550, 950]),
                ([150, 400], [1730, 630])]
    lines = [{"label": f"L{i}", "role": "fit" if i < 3 else "check",
              "points": distorted(np.linspace(a, b, 17), k1)}
             for i, (a, b) in enumerate(segments)]
    return {"session": "synthetic", "source_image_size": [1920, 1080],
            "status": "confirmed", "lines": lines}


class DistortionTests(unittest.TestCase):
    def test_zero_and_nonzero_round_trip(self):
        p = [[20, 30], [1800, 1000], [900, 400]]
        np.testing.assert_allclose(undistort_points(p, make_model([1920, 1080], 0, "s")), p, atol=1e-10)
        np.testing.assert_allclose(undistort_points(distorted(p, .16), make_model([1920, 1080], .16, "s")), p, atol=1e-7)
        with self.assertRaises(ValueError):
            undistort_points([[float("nan"), 2]], make_model([1920, 1080], 0, "s"))
        with self.assertRaises(ValueError):
            undistort_points([[100000, 100000]], make_model([1920, 1080], -.4, "s"))

    def test_recovery_and_check_lines_do_not_tune(self):
        payload = line_fixture()
        model, report = estimate_lines(payload)
        self.assertIsNotNone(model, report)
        self.assertAlmostEqual(model["dist_coeffs"][0], .16, places=5)
        self.assertTrue(all(x["corrected_rms_px"] < 1e-5 for x in report["lines"]))
        changed = copy.deepcopy(payload)
        changed["lines"][3]["points"][6][1] += 20
        other, _ = estimate_lines(changed)
        self.assertEqual(model["dist_coeffs"], other["dist_coeffs"])

    def test_reject_boundary_and_bad_annotations(self):
        model, report = estimate_lines(line_fixture(.42))
        self.assertIsNone(model)
        self.assertTrue(report["rejection_reasons"])
        payload = line_fixture()
        payload["status"] = "candidate"
        with self.assertRaises(ValueError):
            validate_lines_payload(payload)
        payload = line_fixture()
        payload["lines"][0]["points"] = [[2, 2]] * 5
        with self.assertRaises(ValueError):
            validate_lines_payload(payload)

    def test_radial_lines_are_unidentifiable(self):
        payload = line_fixture(0)
        center = np.array([960., 540.])
        for i, line in enumerate(payload["lines"]):
            angle = i * .5
            direction = np.array([np.cos(angle), np.sin(angle)])
            line["points"] = (center + np.linspace(-500, 500, 17)[:, None] * direction).tolist()
        model, report = estimate_lines(payload)
        self.assertIsNone(model)
        self.assertTrue(any("constrain" in r for r in report["rejection_reasons"]))

    def test_nonzero_projection_recovers_known_court_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            handoff = root / "synthetic/stage1_output"
            handoff.mkdir(parents=True)
            cv2.imwrite(str(handoff / "reference.png"), np.full((1080, 1920, 3), 240, np.uint8))
            ground = [700., 650.]
            manifest = {"schema_version": "1.0", "metadata": {"width": 1920, "height": 1080},
                        "reference_frame": {"path": "reference.png"},
                        "shots": [{"shot_id": 1, "ground_contact_point": distorted([ground], .16)[0],
                                   "localization_status": "estimated", "keyframe": {"source_timestamp": 2}}]}
            (handoff / "stage1_manifest.json").write_text(json.dumps(manifest))
            pairs = []
            for i, key in enumerate(["1", "2", "3", "4", "5", "6", "7"]):
                q = canvas_point(*LANDMARKS[key][1])
                p = [q[0] * 1.2 + 100, q[1] * .8 + 100]
                pairs.append({"role": "fit" if i < 4 else "check", "landmark": key,
                              "image": distorted([p], .16)[0], "plane": q})
            annotation = root / "court.json"
            write_new(annotation, {"session": "synthetic", "source_image_size": [1920, 1080],
                                   "plane_size": list(SIZE), "model": "assumed_nba_half_court", "pairs": pairs})
            model, _ = estimate_lines(line_fixture())
            model_path = root / "model.json"
            write_new(model_path, model)
            project(handoff, annotation, root / "corrected", distortion_path=model_path)
            report = json.loads((root / "corrected/court_projection.json").read_text())
            row = report["shots"][0]
            self.assertAlmostEqual(row["court_x_ft_assumed"], ((ground[0]-100)/1.2-500)/18, places=4)
            self.assertAlmostEqual(row["court_y_ft_assumed"], (920-(ground[1]-100)/.8)/18, places=4)
            self.assertLess(max(report["held_out_error_court_pixels"]), .001)

    def test_model_validation_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.json"
            write_new(path, make_model([1920, 1080], .1, "s"))
            read_model(path, "s", [1920, 1080])
            with self.assertRaises(ValueError):
                read_model(path, "other", [1920, 1080])
            with self.assertRaises(FileExistsError):
                write_new(path, {})
            model = make_model([1920, 1080], .1, "s")
            model["camera_matrix"][0][0] = 2
            path.write_text(json.dumps(model))
            with self.assertRaises(ValueError):
                read_model(path, "s", [1920, 1080])

    def test_projection_comparison_missing_uncertain_and_legacy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            handoff = root / "synthetic/stage1_output"
            handoff.mkdir(parents=True)
            cv2.imwrite(str(handoff / "reference.png"), np.full((1080, 1920, 3), 240, np.uint8))
            manifest = {"schema_version": "1.0", "metadata": {"width": 1920, "height": 1080},
                        "reference_frame": {"path": "reference.png"},
                        "shots": [{"shot_id": 1, "ground_contact_point": [700, 650],
                                   "localization_status": "uncertain", "keyframe": {"source_timestamp": 2}},
                                  {"shot_id": 2, "ground_contact_point": None,
                                   "localization_status": "unavailable", "keyframe": {"source_timestamp": 3}}]}
            (handoff / "stage1_manifest.json").write_text(json.dumps(manifest))
            pairs = []
            for i, key in enumerate(["1", "2", "3", "4", "5", "6", "7"]):
                q = canvas_point(*LANDMARKS[key][1])
                pairs.append({"role": "fit" if i < 4 else "check", "landmark": key,
                              "image": [q[0] * 1.2 + 100, q[1] * .8 + 100], "plane": q})
            payload = {"session": "synthetic", "source_image_size": [1920, 1080],
                       "plane_size": list(SIZE), "model": "assumed_nba_half_court", "pairs": pairs}
            annotation = root / "court.json"
            annotation.write_text(json.dumps(payload))
            fit, check, _ = read_pairs(annotation, manifest, "synthetic")
            self.assertEqual((len(fit), len(check)), (4, 3))
            project(handoff, annotation, root / "raw")
            model_path = root / "model.json"
            write_new(model_path, make_model([1920, 1080], 0, "synthetic"))
            project(handoff, annotation, root / "corrected", distortion_path=model_path)
            raw = json.loads((root / "raw/court_projection.json").read_text())
            corrected = json.loads((root / "corrected/court_projection.json").read_text())
            self.assertEqual(raw["shots"], corrected["shots"])
            self.assertEqual(raw["shots"][0]["localization_status"], "uncertain")
            self.assertIsNone(raw["shots"][1]["court_x_ft_assumed"])
            line_report = root / "lines.json"
            write_new(line_report, {"session": "synthetic", "status": "estimated", "candidate_k1": 0,
                                    "lines": [{"label": "L", "role": "check", "raw_rms_px": 0, "corrected_rms_px": 0}]})
            report = compare(root / "raw", root / "corrected", line_report, root / "comparison")
            self.assertEqual(report["shots"][0]["shift_ft_assumed"], 0)
            self.assertTrue((root / "comparison/comparison.png").exists())
            payload["pairs"] = pairs[:5]
            annotation.write_text(json.dumps(payload))
            self.assertEqual(len(read_pairs(annotation, manifest, "synthetic")[1]), 1)
            payload["status"] = "candidate"
            annotation.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                read_pairs(annotation, manifest, "synthetic")

    def test_degenerate_and_horizon(self):
        with self.assertRaises(ValueError):
            estimate([([i, i], [i, i]) for i in range(4)], [([2, 3], [2, 3])])
        with self.assertRaises(ValueError):
            transform(np.array([[1, 0, 0], [0, 1, 0], [1, 0, -1]]), [[1, 2]])


if __name__ == "__main__":
    unittest.main()
