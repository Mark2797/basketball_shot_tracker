import unittest

import cv2
import numpy as np

from stage2.auto_arc import find_outer_arc


class AutomaticArcTests(unittest.TestCase):
    def test_follows_painted_arc_across_the_frame_and_skips_a_tracked_person(self):
        height, width = 720, 1280
        source = np.full((height, width, 3), (170, 188, 208), dtype=np.uint8)

        def arc(x):
            return height * (.787 - .46 * (np.asarray(x) / width - .54)**2)

        xs = np.arange(95, 1140)
        expected = np.column_stack((xs, arc(xs))).round().astype(np.int32)
        cv2.polylines(source, [expected], False, (39, 40, 41), 5, cv2.LINE_AA)
        # A competing stripe and a player occluding part of the arc.
        cv2.line(source, (95, 493), (1120, 533), (15, 190, 225), 4)
        cv2.rectangle(source, (650, 390), (759, 619), (245, 245, 245), -1)
        cv2.line(source, (650, 567), (759, 567), (25, 25, 25), 3)

        detected, regional_counts = find_outer_arc(source, "camera_1", [650, 390, 760, 620])
        series = np.asarray(detected["image"])
        self.assertGreater(len(series), 50)
        self.assertGreaterEqual(min(regional_counts), 7)
        self.assertTrue(np.all((series[:, 0] < 644) | (series[:, 0] > 766)))
        self.assertLess(np.percentile(np.abs(series[:, 1] - arc(series[:, 0])), 90), 4)

    def test_uniform_floor_has_no_validation_samples(self):
        source = np.full((720, 1280, 3), 180, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "insufficient painted support"):
            find_outer_arc(source, "camera_1")
