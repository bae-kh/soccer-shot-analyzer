"""Registered 11 m setup and goal assessment in the normal analyzer path."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from backend import fixed_goal_setup as registered
from backend.camera_geometry import CameraModel
from test_shot_physics import sphere_bbox


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))


class FixedGoalSetupTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / 'output/ai_baseline/_tests'
        parent.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=parent)
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.profiles = self.directory / 'camera'
        self.profiles.mkdir()
        self.setups = self.directory / 'setups'
        self.camera = CameraModel(1920, 1200, [[2000, 0, 960], [0, 2000, 600], [0, 0, 1]],
                                  source='calibration_json')
        self.rotation = cv2.Rodrigues(np.array([.035, .13, -.02]))[0]
        self.translation = np.array([-2.3, -2.15, 14.])
        self.width, self.height = 7.32, 2.44
        rng = np.random.default_rng(28)
        background = np.full((600, 960, 3), 122, dtype=np.uint8)
        for _ in range(1400):
            x, y = rng.integers([5, 5], [955, 595])
            gray = int(rng.integers(45, 230))
            cv2.circle(background, (int(x), int(y)), int(rng.integers(2, 11)), (gray,) * 3, -1)
        self.background = cv2.resize(background, (self.camera.width, self.camera.height))
        world = [[0, 0, 0], [self.width, 0, 0], [self.width, self.height, 0], [0, self.height, 0]]
        self.plane = {'width_m': self.width, 'height_m': self.height,
                      'corners_px': self.camera.project(self.world_to_camera(world)).tolist(),
                      'reference_frame': 0, 'plane_reference': 'rear_edge_goal_line',
                      'pixel_tolerance_px': .5, 'ball_radius_m': .11, 'confirmed_by_user': True}
        profile = {'camera_matrix': self.camera.matrix.tolist(), 'dist_coeffs': [0.] * 5,
                   'resolution': [self.camera.width, self.camera.height], 'rms_error': .2}
        self.profile = self.profiles / 'camera_a.json'
        self.profile.write_text(json.dumps(profile), encoding='utf-8')
        registered.register_fixed_setup('pitch_a', 'camera_a', self.plane, self.background,
                                        setup_dir=self.setups, profile_dir=self.profiles)

    def world_to_camera(self, world):
        return np.asarray(world) @ self.rotation.T + self.translation

    def verify(self, frame, local):
        center = self.camera.project(self.world_to_camera([local]))[0].tolist()
        return registered.verify_fixed_setup('pitch_a', frame, {'bbox': [*center, 30, 30], 'frame_number': 4},
                                             setup_dir=self.setups, profile_dir=self.profiles)

    def test_reuses_geometry_only_for_the_saved_view_and_11m_start(self):
        spot = [self.width / 2, self.height - .11, -11.]
        loaded, status = self.verify(self.background, spot)
        self.assertEqual(status['status'], 'VERIFIED')
        self.assertEqual(status['start_error_m'], 0.)
        self.assertEqual(loaded['goal_plane'], {**self.plane, 'reference_frame': 4})
        for frame, start, reason in (
                (self.background, [spot[0], spot[1], -9.], 'SETUP_START_POSITION_MISMATCH'),
                (self.background[:, :1600], spot, 'SETUP_RESOLUTION_MISMATCH'),
                (cv2.warpAffine(self.background, np.array([[1., 0., 8.], [0., 1., 0.]]),
                                (self.camera.width, self.camera.height)),
                 spot, 'SETUP_VIEW_MISMATCH')):
            with self.subTest(reason=reason):
                rejected, actual = self.verify(frame, start)
                self.assertIsNone(rejected)
                self.assertEqual(actual['reason'], reason)

    def test_saved_setup_cannot_silently_use_a_changed_calibration(self):
        with self.assertRaises(FileExistsError):
            registered.register_fixed_setup('pitch_a', 'camera_a', self.plane, self.background,
                                            setup_dir=self.setups, profile_dir=self.profiles)
        self.profile.write_text(self.profile.read_text(encoding='utf-8') + '\n', encoding='utf-8')
        _, status = self.verify(self.background, [self.width / 2, self.height - .11, -11.])
        self.assertEqual(status['reason'], 'SETUP_UNAVAILABLE')

    def test_stationary_start_requires_support_across_frames(self):
        start = {'bbox': [200, 300, 30, 30], 'confidence': .9, 'frame_number': 2}
        moving = {**start, 'bbox': [214, 305, 30, 30]}
        self.assertFalse(registered.settled_at_start(start, [(1, [moving]), (2, [start]), (3, [moving])]))
        self.assertTrue(registered.settled_at_start(start, [(1, [start]), (2, [start]), (3, [start])]))

    def test_default_video_entrypoint_uses_saved_setup_when_selected(self):
        import analyze_shot
        import main
        from test_analysis_stream import request
        path = self.directory / 'controlled_shot.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30,
                                 (self.camera.width, self.camera.height))
        self.assertTrue(writer.isOpened())
        for frame_number in range(30):
            advance = max(0, frame_number - 6) * .75
            world = [self.width / 2, self.height - .11 - min(.85, advance / 5), advance - 11.]
            left, top, right, bottom = sphere_bbox(self.world_to_camera(world), self.camera)
            frame = self.background.copy()
            cv2.ellipse(frame, (round((left+right)/2), round((top+bottom)/2)),
                        (round((right-left)/2), round((bottom-top)/2)), 0, 0, 360, (10, 230, 10), -1)
            writer.write(frame)
        writer.release()

        def find_ball(frame):
            mask = cv2.inRange(frame, (0, 175, 0), (50, 255, 50))
            x, y, w, h = cv2.boundingRect(mask)
            return [{'bbox': [x+w/2, y+h/2, w, h], 'confidence': .9}] if w and h else []

        analyzer = analyze_shot.ProShootingAnalyzer.__new__(analyze_shot.ProShootingAnalyzer)
        analyzer.callback, analyzer.goal_area = None, None
        analyzer.extract_balls = find_ball
        analyzer.detect_goal_area = lambda *_: None
        analyzer.detect_ball_crops = lambda *_: []
        verify = analyze_shot.verify_fixed_setup

        def analyze_upload(video_path, output_path, callback, capture_options=None):
            analyzer.callback = callback
            return analyzer.run(video_path, output_path, capture_options)

        with patch.dict(os.environ, {'SOCCER_FIXED_GOAL_SETUP': 'pitch_a'}), \
                patch('capture_context.PROFILE_DIR', self.profiles), \
                patch('main.UPLOAD_DIR', str(self.directory)), \
                patch('main.process_video_with_progress', side_effect=analyze_upload), \
                patch('analyze_shot.verify_fixed_setup',
                      side_effect=lambda *args: verify(*args, setup_dir=self.setups, profile_dir=self.profiles)):
            status, body = request(main.app, '/analyze', 'POST',
                                   files={'file': (path.name, path.read_bytes(), 'video/mp4')})
            self.assertEqual(status, 200)
            events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith('data: ')]
            self.assertEqual(events[-1]['type'], 'result', events[-1])
            result = events[-1]['data']
            status, image = request(main.app, '/results/' + result['trajectory_image'], decode=False)
            self.assertEqual(status, 200)
            self.assertIsNotNone(cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR))

        self.assertEqual(result['measurement_context']['fixed_goal_setup']['status'], 'VERIFIED')
        self.assertEqual(result['physical_goal']['status'], 'ESTIMATED_GOAL', result['physical_goal'])
        self.assertEqual(result['goal_prediction']['status'], 'GOAL_LIKELY')
        self.assertEqual(result['physical_goal']['camera_motion_scope'], 'crossing_evidence')


if __name__ == '__main__':
    unittest.main()
