import unittest

import cv2
import numpy as np

from stage2.auto_arc import find_free_throw_arc
from stage2.court_background import FloorStability, masked_background


class MultiframeCourtTests(unittest.TestCase):
    def test_masked_median_excludes_players_and_marks_unsupported_pixels(self):
        clean = np.full((24, 40, 3), 120, np.uint8)
        clean[:, 20:22] = 30
        frames = [clean.copy() for _ in range(8)]
        masks = [np.ones(clean.shape[:2], np.uint8) for _ in frames]
        for image, mask in zip(frames[:5], masks[:5]):
            image[4:14, 13:29] = 255
            mask[4:14, 13:29] = 0
        for mask in masks:
            mask[:, :2] = 0
        fallback = np.full_like(clean, 70)
        background, support, minimum = masked_background(frames, masks, fallback)
        np.testing.assert_array_equal(background[:, 2:], clean[:, 2:])
        np.testing.assert_array_equal(background[:, :2], fallback[:, :2])
        self.assertEqual(minimum, 3)
        self.assertEqual(support[9, 20], 3)
        self.assertEqual(support[0, 0], 0)

    def test_tracks_floor_and_rejects_coherent_camera_shift(self):
        image = np.full((540, 960, 3), 215, np.uint8)
        rng = np.random.default_rng(7)
        for x, y in zip(rng.integers(24, 934, 250), rng.integers(385, 520, 250)):
            cv2.rectangle(image, (x - 4, y - 4), (x + 4, y + 3), (30, 30, 30), -1)
        stable = FloorStability(image, "camera_1", None)
        self.assertIsNone(stable.check(image, None)["reason"])
        translated = cv2.warpAffine(image, np.float32([[1, 0, 6], [0, 1, -3]]), (960, 540))
        self.assertEqual(stable.check(translated, None)["reason"], "camera_motion")

    def test_free_throw_check_excludes_outer_stripe_and_needs_observed_paint(self):
        height, width = 1080, 1920
        image = np.full((height, width, 3), (160, 170, 185), np.uint8)
        xs = np.arange(460, 759)
        y = height * (.757 - 1.05 * (xs / width - .268)**2)
        inner = np.column_stack((xs, y)).round().astype(np.int32)
        outer = inner + [0, 21]
        cv2.polylines(image, [inner], False, (37, 37, 37), 4)
        cv2.polylines(image, [outer], False, (20, 20, 20), 6)
        support = np.ones(image.shape[:2], bool)
        result, _ = find_free_throw_arc(image, "camera_1", {"image": outer.tolist()}, support)
        observed = np.asarray(result["image"])
        self.assertLess(np.max(np.abs(observed[:, 1] - np.interp(observed[:, 0], xs, y))), 3)
        support[:, 500:750] = False
        with self.assertRaisesRegex(ValueError, "insufficient painted support"):
            find_free_throw_arc(image, "camera_1", {"image": outer.tolist()}, support)
