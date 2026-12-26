"""Regression checks for clipped affine scores and finite runs."""
import unittest

import numpy as np

from hummingbird_measurement_sensitivity import buffered_scores, feasible_branch, short_zero
from replay_geometry import windows


class ScoreBoundaryTests(unittest.TestCase):
    def test_overlap_is_clipped_before_testing_a_branch(self):
        cfg = dict(center=0., scale=1., radius=.125,
                   coefficients=[[0., 0., 0.], [1.25, 1., 0.]])
        # Only u=-1 is admissible. The observed u=-1.25 would select the left endpoint.
        scores = buffered_scores(np.array([[0., -1.25, .75]]), cfg, .25)
        np.testing.assert_array_equal(scores, [[0], [0]])

        overlap = np.array([[-1.25, 0.], [-1.5, 0.]])
        # u+1=0 on the first (singleton-width) box. The second box is empty.
        for strict, expected in [(False, [True, False]), (True, [False, False])]:
            got = feasible_branch(overlap, .25, (-1., 1.), [[1., 1., 0.]], strict)
            np.testing.assert_array_equal(got, expected)

    def test_both_endpoint_filters_use_the_state_space(self):
        # Under this normalisation the physical interval becomes [0.5, 1].
        cfg = dict(center=-3., scale=4., radius=.45)
        for coefficients, triple in [([[1, 0, 0], [0, 0, 0]], [.45, .75, .75]),
                                     ([[0, 0, 0], [1, 0, 0]], [.75, .75, .45])]:
            cfg["coefficients"] = coefficients
            scores = buffered_scores(np.array([triple]), cfg, .0625)
            np.testing.assert_array_equal(scores, [[0], [0]])

    def test_prefix_and_suffix_roles_on_short_runs(self):
        cfg = dict(center=0., scale=1., radius=.45, step=2,
                   coefficients=[[0., 1., 0.], [0., 0., 1.]])
        trace = np.array([0., .8, .4, -.2, .6, -.7, 0., -.1, .4, .65, -.8, .9])
        for length in (7, 8, 9, len(trace)):
            w = windows(trace[:length], cfg["step"])
            left, right = buffered_scores(w[:, :3], cfg, .01)
            other_left, other_right = buffered_scores(w[:, 1:], cfg, .01)
            prefix_starts = set(range(len(w)))
            suffix_starts = {k + cfg["step"] for k in prefix_starts}
            scores = []
            for k in range(len(w)):
                scores.append(left[k] + right[k] if k in suffix_starts else 2 * left[k])
                scores.append(other_left[k] + other_right[k] if k + cfg["step"] in prefix_starts
                              else 2 * other_right[k])
            self.assertEqual(short_zero(w, cfg, .01), np.mean(np.array(scores) == 0))


if __name__ == "__main__":
    unittest.main()
