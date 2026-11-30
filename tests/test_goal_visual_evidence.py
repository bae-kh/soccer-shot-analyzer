import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from backend.automatic_analysis import automatic_comment, resolve_goal_verdict
from backend.goal_review import is_user_confirmed_goal
from backend.goal_visual_evidence import assess_goal_visual_evidence


class GoalVisualEvidenceTests(unittest.TestCase):
    def assess(self, frame_numbers, motion='FIXED_CANDIDATE', boxes=None):
        boxes = boxes or {}
        rows = [{'frame_number': f, 'source': 'yolo', 'observed': True,
                 'confidence': .8, 'ball_bbox': boxes.get(f, [80 + 2*f, 80, 100 + 2*f, 100])}
                for f in frame_numbers]
        goal = {'goal_bbox': [10, 10, 300, 200],
                'events': [{'outside_frame': 7, 'first_inside_frame': 10, 'confirmation_frame': 11}]}
        check = Mock(return_value={'status': motion})
        with patch('backend.goal_visual_evidence.cv2.VideoCapture') as capture, \
                patch('backend.goal_visual_evidence._mesh_motion', return_value={'sample_region_px': [10, 10, 70, 70]}):
            capture.return_value.read.return_value = (True, object())
            result = assess_goal_visual_evidence('video.mp4', rows, goal, {'fps': 30, 'frame_count': 40}, check)
        return result, check

    def test_requires_separate_time_windows(self):
        short, check = self.assess([12, 15])
        self.assertEqual(short['status'], 'INSUFFICIENT_EVIDENCE')
        check.assert_not_called()

        sustained, check = self.assess([12, 15, 18, 21, 24])
        self.assertEqual(sustained['status'], 'NET_MOTION_NEAR_BALL')
        self.assertEqual(sustained['continued_inside_frames'], [21, 24])
        check.assert_called_once_with([7, 11, 8, 12, 14, 18, 21, 24])

    def test_requires_distinct_inside_observations_after_motion(self):
        cases = ({21: [116, 80, 136, 100], 24: [116, 80, 136, 100]},
                 {24: [125, 0, 145, 9]})
        for boxes in cases:
            with self.subTest(boxes=boxes):
                result, check = self.assess([12, 15, 18, 21, 24], boxes=boxes)
                self.assertEqual(result['status'], 'INSUFFICIENT_EVIDENCE')
                check.assert_not_called()

    def test_motion_evidence_does_not_survive_a_moving_camera(self):
        result, check = self.assess([12, 15, 18, 21, 24], motion='MOVING')
        self.assertEqual(result['status'], 'INSUFFICIENT_EVIDENCE')
        check.assert_called_once()

    def test_visual_goal_is_available_without_changing_measured_goal(self):
        visual, _ = self.assess([12, 15, 18, 21, 24])
        physical = {'status': 'UNDETERMINED', 'reason': 'GOAL_PLANE_REQUIRED'}
        entry = {'status': 'CANDIDATE_OBSERVED', 'visual_evidence': visual}
        verdict = resolve_goal_verdict(physical, entry)
        self.assertEqual(verdict['status'], 'GOAL')
        self.assertEqual(verdict['basis'], 'VIDEO_NET_AND_BALL_EVIDENCE')
        self.assertEqual(physical['status'], 'UNDETERMINED')
        unsupported = {**entry, 'visual_evidence': {**visual, 'continued_inside_frames': []}}
        self.assertEqual(resolve_goal_verdict(physical, unsupported)['status'], 'UNDETERMINED')

    def test_measured_outside_takes_priority(self):
        physical = {'status': 'ESTIMATED_OUTSIDE', 'reason': 'CONDITIONAL_OBSERVED_PLANE_CROSSING',
                    'events': [{'outcome': 'ESTIMATED_OUTSIDE', 'before_frame': 14, 'behind_frame': 22,
                                'crossing_normalized': [-.2, .5]}]}
        visual, _ = self.assess([12, 15, 18, 21, 24])
        verdict = resolve_goal_verdict(physical, {'status': 'CANDIDATE_OBSERVED', 'visual_evidence': visual},
                                       user_confirmed=True)
        self.assertEqual((verdict['status'], verdict['basis']), ('OUTSIDE', 'MEASURED_PLANE_ESTIMATE'))

    def test_user_confirmation_has_an_explicit_basis(self):
        physical = {'status': 'UNDETERMINED', 'reason': 'GOAL_PLANE_REQUIRED'}
        verdict = resolve_goal_verdict(physical, {}, user_confirmed=True)
        self.assertEqual((verdict['status'], verdict['basis']), ('GOAL', 'USER_REVIEW'))
        self.assertEqual(physical['status'], 'UNDETERMINED')

    def test_review_matches_the_upload_bytes_and_not_the_filename(self):
        work = Path(__file__).resolve().parents[1] / 'output' / 'ai_baseline' / '_tests'
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as directory:
            directory = Path(directory)
            uploaded = directory / 'renamed-upload.mp4'
            uploaded.write_bytes(b'confirmed video bytes')
            different = directory / 'video7.mp4'
            different.write_bytes(b'different clip bytes')
            reviews = directory / 'goal_reviews.json'
            fingerprint = hashlib.sha256(uploaded.read_bytes()).hexdigest()
            reviews.write_text(json.dumps({'schema_version': 1, 'confirmed_goals': {fingerprint: 'video7.mp4'}}))
            self.assertTrue(is_user_confirmed_goal(uploaded, reviews))
            self.assertFalse(is_user_confirmed_goal(different, reviews))
            self.assertFalse(is_user_confirmed_goal(uploaded, directory / 'missing.json'))

    def test_result_text_keeps_visual_inference_and_line_result_distinct(self):
        text = automatic_comment({'status': 'UNDETERMINED'}, {}, {'value': None},
                                 {'visual_evidence': {'status': 'NET_MOTION_NEAR_BALL'}})
        self.assertIn('영상 근거 골인 추정', text)
        self.assertIn('실제 골라인 전체 통과 여부는 미확정', text)

    def test_confirmed_goal_comment_preserves_speed_and_score(self):
        physical = {'status': 'UNDETERMINED', 'reason': 'GOAL_PLANE_REQUIRED'}
        entry = {'status': 'CANDIDATE_OBSERVED'}
        verdict = resolve_goal_verdict(physical, entry, user_confirmed=True)
        text = automatic_comment({'status': 'UNDETERMINED'}, {'speed': 90.2},
                                 {'value': 66.6, 'max_points': 100, 'rule_set_id': 'week10_video_v1'},
                                 entry, verdict=verdict)
        self.assertIn('골인으로 판정했습니다.', text)
        self.assertNotIn('미확정', text)
        self.assertIn('90.2 km/h', text)
        self.assertIn('66.6점', text)
