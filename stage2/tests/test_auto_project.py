from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stage2.auto_project import FEATURES, SESSIONS, _evaluate, _transfer, run
from stage2.artifacts import stage2_output_dir


class AutomaticProjectionValidationTests(TestCase):
    def test_output_destinations_and_custom_root(self):
        self.assertEqual(stage2_output_dir("session_01"),
                         Path(__file__).resolve().parents[1] / "stage_2_outputs" / "session_01")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            existing = root / "custom" / "session_01" / "runs" / "run1"
            existing.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                run(root / "inputs", "run1", output_root=root / "custom")

    def test_reference_pool_excludes_both_target_views_and_matches_sideline_camera(self):
        targets = {name: {
            "calibration": {"session": name, "camera_search": "camera_2" if name.endswith("-2") else "camera_1"},
            "court": dict.fromkeys(FEATURES),
        } for name in SESSIONS}

        def check(target, feature, sources):
            return {"passed": feature == "outer_arc",
                    "reference_sessions": [source["calibration"]["session"] for source in sources]}, None, None

        with patch("stage2.auto_project._check", side_effect=check):
            report, _, _ = _evaluate("session_01-2", targets)
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(report["checks"]["outer_arc"]["reference_sessions"],
                         ["session_02", "session_02-2", "session_03", "session_03-2"])
        self.assertEqual(report["checks"]["right_sideline"]["reference_sessions"],
                         ["session_02-2", "session_03-2"])

    def test_sideline_reference_stays_inside_common_observed_interval(self):
        first = np.array([[900, 100], [910, 200], [920, 300]])
        second = np.array([[915, 180], [925, 280], [935, 380]])
        sources = [{"court": {"right_sideline": p}} for p in (first, second)]
        curve, axis, low, high = _transfer(sources, "right_sideline")
        self.assertEqual((axis, low, high), (1, 180, 300))
        np.testing.assert_allclose(curve, [[911.5, 180], [923.5, 300]])
