import unittest

import numpy as np

from backend.trajectory_render import _curve_segments, _draw_direction, _smooth_centers, representative_image


def observation(frame, x, y=50):
    return {'frame_number': frame, 'observed': True, 'source': 'yolo', 'raw_center': [x, y]}


class TrajectoryRenderTests(unittest.TestCase):
    def test_curve_keeps_anchors_and_stays_within_each_interval(self):
        points = np.array([[10., 70.], [40., 20.], [60., 20.], [75., 55.]])
        segments = _curve_segments(points)
        for segment, left, right in zip(segments, points, points[1:]):
            np.testing.assert_array_equal(segment[0], left)
            np.testing.assert_array_equal(segment[-1], right)
            self.assertTrue(np.all(segment >= np.minimum(left, right)))
            self.assertTrue(np.all(segment <= np.maximum(left, right)))

    def test_curve_handles_repeated_positions(self):
        points = np.array([[30., 40.], [30., 40.], [30., 40.], [50., 70.]])
        segments = _curve_segments(points)
        self.assertTrue(all(np.isfinite(segment).all() for segment in segments))
        np.testing.assert_array_equal(segments[0], np.tile([30, 40], (3, 1)))

    def test_direction_arrow_follows_time_and_skips_short_tracks(self):
        forward = np.zeros((100, 300, 3), dtype=np.uint8)
        reverse = forward.copy()
        points = np.array([[30., 50.], [270., 50.]])
        _draw_direction(forward, points, 3)
        _draw_direction(reverse, points[::-1], 3)
        self.assertGreater(forward[50, 156, 0], 150)
        self.assertLess(reverse[50, 156, 0], 100)
        short = np.zeros_like(forward)
        _draw_direction(short, np.array([[30., 50.], [40., 50.]]), 3)
        self.assertFalse(short.any())

    def test_smoothing_preserves_original_points_endpoints_and_evidence(self):
        rows = [observation(0, 20), observation(1, 40, 56), observation(2, 60),
                observation(3, 80, 56), observation(4, 100)]
        points = _smooth_centers(rows, max_shift=2, pinned_frame=3)
        np.testing.assert_array_equal(points[[0, 3, 4]], [[20, 50], [80, 56], [100, 50]])
        self.assertLess(points[1, 1], 56)
        self.assertLessEqual(np.linalg.norm(points[1] - [40, 56]), 2 + 1e-9)
        self.assertEqual(rows[1]['raw_center'], [40, 56])

    def test_short_gap_uses_dashes_between_observations(self):
        frame = np.zeros((120, 600, 3), dtype=np.uint8)
        rows = [observation(0, 20), observation(1, 60),
                {'frame_number': 2, 'observed': False, 'source': 'kalman_prediction', 'x': 90, 'y': 10},
                observation(3, 120), observation(4, 160)]
        image = representative_image(frame, rows)
        self.assertTrue(image[50, 40].any())
        dashes = image[50, 65:115, 1] > 100
        self.assertTrue(dashes.any())
        self.assertFalse(dashes.all())
        self.assertFalse(image[10, 90].any())
        self.assertTrue(image[50, 140].any())

    def test_long_time_or_large_jump_leaves_a_gap(self):
        frame = np.zeros((120, 600, 3), dtype=np.uint8)
        for end_frame, end_x in ((7, 120), (3, 200)):
            with self.subTest(end_frame=end_frame, end_x=end_x):
                rows = [observation(0, 20), observation(1, 60), observation(end_frame, end_x)]
                image = representative_image(frame, rows)
                self.assertFalse(image[:, 70:end_x - 10].any())

    def test_image_candidate_retains_later_observations(self):
        frame = np.zeros((300, 1440, 3), dtype=np.uint8)
        rows = [observation(index, x) for index, x in enumerate((20, 60, 100, 140, 180))]
        candidate = {'events': [{'first_inside_frame': 2, 'entry_image_position': [100, 50]}]}
        image = representative_image(frame, rows, goal_entry=candidate)
        early_width = np.count_nonzero(image[:, 40, 1] > 100)
        later_width = np.count_nonzero(image[:, 160, 1] > 100)
        self.assertGreater(early_width, later_width)
        self.assertGreater(later_width, 0)

    def test_entry_with_late_camera_motion_ends_at_verified_frame(self):
        frame = np.zeros((120, 260, 3), dtype=np.uint8)
        rows = [observation(index, x) for index, x in enumerate((20, 60, 100, 140, 180))]
        candidate = {'camera_motion_scope': 'entry_evidence', 'events': [
            {'first_inside_frame': 1, 'confirmation_frame': 2, 'entry_image_position': [60, 50]}]}
        image = representative_image(frame, rows, goal_entry=candidate)
        self.assertTrue(image[50, 80].any())
        self.assertFalse(image[:, 120:].any())

    def test_large_direction_change_keeps_observed_turn(self):
        rows = [observation(0, 20), observation(1, 60), observation(2, 25)]
        points = _smooth_centers(rows, max_shift=3, pinned_frame=None)
        np.testing.assert_array_equal(points[1], [60, 50])

    def test_crossing_limits_the_display_to_the_first_full_crossing_frame(self):
        frame = np.zeros((120, 220, 3), dtype=np.uint8)
        rows = [observation(index, x) for index, x in enumerate((20, 60, 100, 140, 180))]
        for status, position in (('ESTIMATED_GOAL', [.5, .5]), ('ESTIMATED_OUTSIDE', [1.2, .5])):
            with self.subTest(status=status):
                physical = {'status': status, 'events': [{'before_frame': 1, 'behind_frame': 2,
                             'crossing_normalized': position, 'outcome': status}]}
                image = representative_image(frame, rows, physical_goal=physical)
                self.assertTrue(image[50, 80].any())
                self.assertFalse(image[:, 120:].any())
