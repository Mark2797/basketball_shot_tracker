"""Verify UI transitions and display-to-original coordinates without a desktop."""

import unittest

import numpy as np

from stage2.court_annotator import CourtAnnotationSession
from stage2.court_model import LANDMARKS, canvas_point, court_image


class CourtAnnotatorTests(unittest.TestCase):
    def make_state(self):
        return CourtAnnotationSession(np.zeros((1080, 1920, 3), np.uint8),
                                      court_image(), LANDMARKS, canvas_point, 4, 1)

    def test_button_selection_source_coordinates_and_roles(self):
        state = self.make_state()
        state.click(200, 200)
        self.assertEqual(state.pairs, [])
        self.assertIn("First choose", state.message)
        for index in range(5):
            x, y, _, _ = state.button_rect(index)
            state.click(x+10, y+10)
            self.assertEqual(state.pending, str(index+1))
            state.click(200, 200)
        self.assertTrue(state.complete)
        np.testing.assert_allclose(state.pairs[0]["image"], [480, 240])
        self.assertEqual([p["role"] for p in state.pairs], ["fit"]*4 + ["check"])

    def test_undo_duplicate_and_template_marker(self):
        state = self.make_state()
        state.select("1")
        state.undo()
        self.assertIsNone(state.pending)
        q = np.array(canvas_point(*LANDMARKS["2"][1])) * state.plan_scale + state.plan_origin
        state.click(*q)
        self.assertEqual(state.pending, "2")
        state.click(200, 200)
        state.select("2")
        self.assertIsNone(state.pending)
        self.assertIn("already used", state.message)
        state.undo()
        self.assertEqual(state.pairs, [])
        self.assertEqual(state.render().shape, (695, 1180, 3))


if __name__ == "__main__":
    unittest.main()
