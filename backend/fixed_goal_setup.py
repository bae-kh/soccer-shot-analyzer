"""Register and verify a reusable camera and goal-line setup."""

import base64
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np

try:
    from .camera_geometry import _background_features, _background_pair
    from .capture_context import PROFILE_DIR, camera_for_options
    from .goal_measurement import _local, _pose, validate_goal_plane
except ImportError:
    from camera_geometry import _background_features, _background_pair
    from capture_context import PROFILE_DIR, camera_for_options
    from goal_measurement import _local, _pose, validate_goal_plane


SETUP_DIR = Path(__file__).resolve().parent / 'fixed_goal_setups'
PENALTY_DISTANCE_M = 11.
START_TOLERANCE_M = .35
REJECTION_MESSAGES = {
    'SETUP_UNAVAILABLE': '저장한 고정 촬영 설정이나 카메라 보정을 불러올 수 없습니다.',
    'SETUP_RESOLUTION_MISMATCH': '영상 해상도가 고정 촬영 기준과 다릅니다.',
    'SETUP_VIEW_MISMATCH': '저장된 구도와 영상이 일치하지 않습니다. 카메라 위치·렌즈·줌을 확인해 주세요.',
    'SETUP_START_POSITION_MISMATCH': '공의 출발 위치가 저장된 11m 기준점과 일치하지 않습니다.',
    'SETUP_START_UNVERIFIED': '고정 촬영 설정을 확인할 시작 공 관측이 부족합니다.',
}


def _setup_path(setup_id, setup_dir):
    if not isinstance(setup_id, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', setup_id):
        raise ValueError('Invalid fixed_goal_setup_id')
    return Path(setup_dir or SETUP_DIR) / (setup_id + '.json')


def _profile(camera_id, width, height, profile_dir):
    if not isinstance(camera_id, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', camera_id):
        raise ValueError('Invalid camera profile ID')
    profile_dir = Path(profile_dir or PROFILE_DIR)
    options = {'intrinsics_profile_id': camera_id, 'same_camera_settings': True, 'uncropped': True}
    camera, calibration = camera_for_options(width, height, options, profile_dir)
    if calibration['problems'] or not camera.calibrated:
        raise ValueError('A matching calibrated camera profile is required')
    digest = hashlib.sha256((profile_dir / (camera_id + '.json')).read_bytes()).hexdigest()
    return camera, digest


def _reference_gray(frame):
    scale = min(1., 960 / frame.shape[1])
    resized = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
    return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)


def _setup_geometry(plane, camera):
    points = np.array(plane['corners_px'], dtype=float)
    contour = points.astype(np.float32)
    if (np.any(points < 0) or np.any(points >= [camera.width, camera.height])
            or not cv2.isContourConvex(contour) or cv2.contourArea(contour, oriented=True) < 100):
        raise ValueError('Invalid goal corners for the reference image')
    pose = _pose(points, plane, camera)
    rotation, translation, sign, _ = pose
    ball = np.array([plane['width_m'] / 2, plane['height_m'] - plane['ball_radius_m'],
                     -sign * PENALTY_DISTANCE_M])
    center = rotation @ ball + translation
    pixel = camera.project([center])[0]
    if center[2] <= plane['ball_radius_m'] or np.any(pixel < 0) or np.any(pixel >= [camera.width, camera.height]):
        raise ValueError('The 11 m ball position must be visible in the reference image')
    return pose, pixel


def register_fixed_setup(setup_id, camera_id, goal_plane, reference, *, setup_dir=None, profile_dir=None):
    """Register one measured opening and an original, uncropped reference image."""
    path = _setup_path(setup_id, setup_dir)
    if reference is None or reference.ndim != 3:
        raise ValueError('An original goal reference image is required')
    height, width = reference.shape[:2]
    plane = validate_goal_plane(goal_plane)
    if not plane:
        raise ValueError('Measured goal geometry is required')
    plane['reference_frame'] = 0
    camera, digest = _profile(camera_id, width, height, profile_dir)
    _, pixel = _setup_geometry(plane, camera)
    gray = _reference_gray(reference)
    features = _background_features(gray)
    if not _background_pair(features, features, gray.shape)['usable']:
        raise ValueError('Reference image needs spatially distributed background features')
    ok, png = cv2.imencode('.png', gray)
    if not ok:
        raise ValueError('Could not encode goal reference image')
    record = {'schema_version': 1, 'camera_profile_id': camera_id, 'camera_sha256': digest,
              'resolution': [width, height], 'goal_plane': plane,
              'reference_gray_png': base64.b64encode(png).decode('ascii')}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / 'setup.json'
        staged.write_text(json.dumps(record, allow_nan=False), encoding='utf-8')
        if os.name == 'nt':
            staged.rename(path)
        else:
            os.link(staged, path)
    return {'id': setup_id, 'path': str(path.resolve()), 'penalty_distance_m': PENALTY_DISTANCE_M,
            'expected_ball_center_px': pixel.tolist()}


def match_reference(reference, frame, control_points, max_error_px):
    gray = _reference_gray(frame)
    if gray.shape != reference.shape:
        return False
    transform = _background_pair(_background_features(reference), _background_features(gray), gray.shape)
    if not transform['usable']:
        return False
    scale = np.array([gray.shape[1] / frame.shape[1], gray.shape[0] / frame.shape[0]])
    points = np.asarray(control_points) * scale
    predicted = cv2.transform(points[None, :, :], np.asarray(transform['transform']))[0]
    shift = np.max(np.linalg.norm((predicted - points) / scale, axis=1))
    error = transform['median_error_px'] / min(scale)
    return bool(shift + error <= max_error_px)


def settled_at_start(initial, preview):
    center = initial['bbox'][:2]
    tolerance = max(3., .15 * min(initial['bbox'][2:]))
    observed = {number for number, detections in preview
                if abs(number - initial['frame_number']) <= 4
                and any(detection['confidence'] >= .12 and
                        math.dist(center, detection['bbox'][:2]) <= tolerance for detection in detections)}
    return len(observed) >= 3


def verify_fixed_setup(setup_id, frame, initial, *, setup_dir=None, profile_dir=None):
    """Read a setup and require a matching view and an observed ball at 11 m."""
    result = {'id': setup_id, 'status': 'REJECTED', 'reason': 'SETUP_UNAVAILABLE',
              'penalty_distance_m': PENALTY_DISTANCE_M, 'start_tolerance_m': START_TOLERANCE_M}
    try:
        record = json.loads(_setup_path(setup_id, setup_dir).read_text(encoding='utf-8'))
        if record['schema_version'] != 1:
            return None, result
        height, width = frame.shape[:2]
        if record['resolution'] != [width, height]:
            return None, {**result, 'reason': 'SETUP_RESOLUTION_MISMATCH'}
        camera, digest = _profile(record['camera_profile_id'], width, height, profile_dir)
        if digest != record['camera_sha256']:
            return None, result
        plane = validate_goal_plane(record['goal_plane'])
        pose, expected = _setup_geometry(plane, camera)
        reference = cv2.imdecode(np.frombuffer(base64.b64decode(record['reference_gray_png'], validate=True),
                                               dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        points = [*plane['corners_px'], expected.tolist()]
    except (OSError, ValueError, TypeError, KeyError, cv2.error):
        return None, result
    if reference is None or not match_reference(reference, frame, points, plane['pixel_tolerance_px']):
        return None, {**result, 'reason': 'SETUP_VIEW_MISMATCH'}

    if initial is None:
        return None, {**result, 'reason': 'SETUP_START_UNVERIFIED'}
    ray = camera.rays([initial['bbox'][:2]])[0]
    rotation, translation, _, _ = pose
    down = rotation[:, 1]
    projection = float(down @ ray)
    if abs(projection) < 1e-8:
        return None, {**result, 'reason': 'SETUP_START_UNVERIFIED'}
    distance = (plane['height_m'] - plane['ball_radius_m'] + down @ translation) / projection
    local = _local(ray * distance, pose)
    error = math.hypot(local[0] - plane['width_m'] / 2, local[2] + PENALTY_DISTANCE_M)
    if distance <= 0 or not math.isfinite(error) or error > START_TOLERANCE_M:
        return None, {**result, 'reason': 'SETUP_START_POSITION_MISMATCH'}
    plane['reference_frame'] = initial['frame_number']
    return {'camera_profile_id': record['camera_profile_id'], 'goal_plane': plane,
            'reference': reference, 'control_points': points}, {
                **result, 'status': 'VERIFIED', 'reason': None, 'start_error_m': round(error, 3),
                'reference_frame': initial['frame_number']}


def fixed_setup_matches_frames(video_path, setup, frames):
    capture = cv2.VideoCapture(str(video_path))
    try:
        for number in sorted(set(frames)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, number)
            readable, frame = capture.read()
            if not readable or not match_reference(setup['reference'], frame, setup['control_points'],
                                                   setup['goal_plane']['pixel_tolerance_px']):
                return False
        return True
    finally:
        capture.release()
