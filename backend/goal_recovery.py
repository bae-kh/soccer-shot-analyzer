"""Re-detect weak ball observations around the goal opening."""

import math

import cv2

try:
    from .ball_observation import BallObservationGuard
    from .goal_entry import assess_goal_entry
except ImportError:
    from ball_observation import BallObservationGuard
    from goal_entry import assess_goal_entry


def recover_goal_entry(video_path, trajectory, goal_area, metadata, summary, assessment,
                       seed_frame, initial_bbox, detect_crop):
    # A real detector decision is required on both sides of the continuity gap.
    # This pass never fills a missing or prediction-only frame.
    if assessment['reason'] != 'ENTRY_CONTINUITY_UNVERIFIED':
        return assessment
    x1, y1, x2, y2 = assessment['goal_bbox']
    targets = []
    for row in trajectory:
        validation = row.get('observation_validation') or {}
        if (row['source'] != 'yolo' or not row['observed'] or (row['confidence'] or 0) >= .12
                or not validation.get('accepted') or not row['ball_bbox']):
            continue
        x, y = row['raw_center']
        left, top, right, bottom = row['ball_bbox']
        diameter = min(right - left, bottom - top)
        if diameter >= 5 and x1 - diameter <= x <= x2 + diameter and y1 - diameter <= y <= y2 + diameter:
            targets.append((row, diameter))
    if not targets:
        return assessment

    guard = BallObservationGuard(seed_frame, initial_bbox)
    capture = cv2.VideoCapture(str(video_path))
    redetected = {}
    try:
        for row, diameter in targets:
            number = row['frame_number']
            capture.set(cv2.CAP_PROP_POS_FRAMES, number)
            readable, frame = capture.read()
            if not readable:
                continue
            guard.begin_frame(number, frame)
            for detection in detect_crop(frame, row['raw_center']):
                x, y, w, h = detection['bbox']
                if (detection['confidence'] < .12 or math.dist((x, y), row['raw_center']) > .35 * diameter
                        or not .7 <= min(w, h) / diameter <= 1.4 or max(w, h) > 1.5 * min(w, h)):
                    continue
                appearance = guard.inspect(frame, detection['bbox'], 'yolo')
                if appearance['accepted']:
                    redetected[number] = {**row, 'detector': 'goal_roi', 'raw_center': [x, y],
                                          'ball_bbox': [x-w/2, y-h/2, x+w/2, y+h/2],
                                          'confidence': detection['confidence'],
                                          'observation_validation': appearance}
                    break
    finally:
        capture.release()
    if not redetected:
        return assessment

    updated = [redetected.get(row['frame_number'], row) for row in trajectory]
    result = assess_goal_entry(updated, goal_area, metadata, summary, assessment['camera_motion'])
    if result['status'] != 'CANDIDATE_OBSERVED':
        return assessment
    used = {frame for event in result['events'] for frame in event['continuity_frames']}
    result['redetected_observations'] = [row for number, row in redetected.items() if number in used]
    return result
