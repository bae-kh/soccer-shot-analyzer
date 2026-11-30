"""Retry weak early-flight observations on original video pixels."""

import math

import cv2
import numpy as np

try:
    from .ball_observation import BallObservationGuard
    from .shot_physics import _diameter, _metric_rejection, estimate_shot
except ImportError:
    from ball_observation import BallObservationGuard
    from shot_physics import _diameter, _metric_rejection, estimate_shot


RETRY_REASONS = {'INSUFFICIENT_FLIGHT_OBSERVATIONS', 'FLIGHT_INTERVAL_TOO_SHORT',
                 'SPEED_UNCERTAINTY_HIGH', 'BALL_SIZE_INCONSISTENT'}


def recover_speed(video_path, trajectory, metadata, camera, estimate, assess_motion,
                  initial, seed_frame, size_inspector, detect_crop):
    """Replace only weak speed inputs when fresh detections pass the original fit."""
    segment = estimate['flight_segment']
    selected = set(segment.get('selected_frame_numbers', []))
    if (estimate['failure_reason'] not in RETRY_REASONS or len(selected) < 2
            or estimate['camera_motion']['status'] != 'FIXED_CANDIDATE'):
        return estimate
    fps = metadata['measurement_context']['timing']['effective_capture_fps'] or metadata['fps']
    width, height = metadata['width'], metadata['height']
    start = trajectory[0]['frame_number']
    last_frame = segment['start_frame'] + math.floor(fps * segment['max_window_sec'] + 1e-9)
    if segment['reason'] in {'POSITION_JUMP', 'POSSIBLE_CONTACT_OR_DIRECTION_CHANGE'}:
        last_frame = min(last_frame, segment['stop_frame'] - 1)
    rows = [row for row in trajectory if start < row['frame_number'] <= last_frame]
    guides = [row for row in trajectory if row['source'] == 'yolo' and row['ball_bbox'] is not None]
    anchors = [row for row in trajectory if row['frame_number'] in selected]
    duplicates = {r['frame_number'] for r in segment['excluded_observations']
                  if r['reason'] == 'NEAR_DUPLICATE_OBSERVATION'}
    first_frame = (segment['start_frame'] if estimate['failure_reason'] == 'SPEED_UNCERTAINTY_HIGH'
                   else start + 1)
    targets = [row for row in rows if row['frame_number'] >= first_frame and row['frame_number'] not in duplicates
               and _metric_rejection(row, width, height)]
    if not targets:
        return estimate

    guard = BallObservationGuard(seed_frame, initial['bbox'])
    capture = cv2.VideoCapture(str(video_path))
    recovered = {}
    try:
        for row in targets:
            number = row['frame_number']
            nearest = min(anchors, key=lambda anchor: abs(anchor['frame_number'] - number))
            if abs(nearest['frame_number'] - number) > max(2, round(fps * .17)):
                continue
            before = [guide for guide in guides if guide['frame_number'] < number]
            after = [guide for guide in guides if guide['frame_number'] > number]
            if row['source'] == 'yolo':
                center = row['raw_center']
            elif before and after:
                left, right = before[-1], after[0]
                fraction = (number - left['frame_number']) / (right['frame_number'] - left['frame_number'])
                center = (1 - fraction) * np.array(left['raw_center']) + fraction * np.array(right['raw_center'])
            elif row['observed']:
                center = row['raw_center']
            else:
                left, right = sorted(sorted(anchors, key=lambda a: abs(a['frame_number'] - number))[:2],
                                     key=lambda a: a['frame_number'])
                fraction = (number - left['frame_number']) / (right['frame_number'] - left['frame_number'])
                center = (1 - fraction) * np.array(left['raw_center']) + fraction * np.array(right['raw_center'])
            capture.set(cv2.CAP_PROP_POS_FRAMES, number)
            readable, frame = capture.read()
            if not readable:
                continue
            guard.begin_frame(number, frame)
            diameter = _diameter(nearest)
            for detection in detect_crop(frame, center):
                u, v, w, h = detection['bbox']
                if math.hypot(u - center[0], v - center[1]) > diameter:
                    continue
                if not .65 <= min(w, h) / diameter <= 1.5:
                    continue
                bbox = [u - w/2, v - h/2, u + w/2, v + h/2]
                validation = guard.inspect(frame, detection['bbox'], 'yolo',
                                           previous_center=nearest['raw_center'],
                                           previous_radius=diameter / 2)
                if not validation['accepted']:
                    continue
                candidate = {**row, 'source': 'yolo', 'observed': True, 'detector': 'flight_roi',
                             'x': u, 'y': v, 'raw_center': [u, v], 'ball_bbox': bbox,
                             'radius_px': min(w, h) / 2, 'confidence': detection['confidence'],
                             'observation_validation': validation,
                             'ball_size_quality': size_inspector.inspect(frame, bbox)}
                if not _metric_rejection(candidate, width, height):
                    recovered[number] = candidate
                    break
    finally:
        capture.release()

    retry = estimate
    refit = None
    used = []
    if recovered:
        revised = [recovered.get(row['frame_number'], row) for row in trajectory]
        refit = estimate_shot(revised, metadata, camera, assess_motion=assess_motion)
        used = sorted(recovered.keys() & set(refit['flight_segment']['selected_frame_numbers']))
        if used and refit['measurement_status'] == 'ESTIMATED':
            retry = refit
    retry['physics_diagnostics']['flight_recovery'] = {
        'initial_failure_reason': estimate['failure_reason'],
        'initial_flight_points': segment['point_count'],
        'redetected_frames': sorted(recovered),
        'used_frames': used if retry is not estimate else [],
        'used_observations': [recovered[number] for number in used] if retry is not estimate else [],
        'refit_failure_reason': refit['failure_reason'] if refit is not None else None,
        'refit_flight_points': refit['flight_segment']['point_count'] if refit is not None else None,
    }
    return retry
