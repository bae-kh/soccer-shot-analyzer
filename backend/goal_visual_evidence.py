"""Look for visible mesh movement near the ball after a projected goal entry."""

import math

import cv2
import numpy as np


def _mesh_motion(before, after, box, previous_box, goal):
    left, top, right, bottom = box
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    radius = min(right - left, bottom - top) / 2
    if radius < 4 or not (goal[0] + radius < center_x < goal[2] - radius
                          and goal[1] + radius < center_y < goal[3] - radius):
        return None
    extent = max(55., min(130., 8 * radius))
    x1 = round(max(goal[0] + 10, center_x - extent))
    y1 = round(max(goal[1] + 10, center_y - extent))
    x2 = round(min(goal[2] - 10, center_x + extent))
    y2 = round(min(goal[3] - 10, center_y + extent))
    if min(x2 - x1, y2 - y1) < 45:
        return None
    before = before[y1:y2, x1:x2]
    after = after[y1:y2, x1:x2]
    old_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    new_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(before, cv2.COLOR_BGR2HSV)[:, :, 1]
    y, x = np.indices(old_gray.shape)
    x, y = x + x1, y + y1
    distance = np.hypot(x - center_x, y - center_y)
    contrast = old_gray.astype(float) - cv2.GaussianBlur(old_gray, (9, 9), 0)
    # Sample thin, bright features around the ball, excluding the ball itself.
    mesh = ((saturation < 85) & (old_gray > 160) & (contrast > 12)
            & (distance > 1.8 * radius) & (distance < 7 * radius))
    if previous_box:
        a, b, c, d = previous_box
        mesh &= np.hypot(x - (a + c) / 2, y - (b + d) / 2) > max(2 * radius, (c - a + d - b) / 2)
    count = np.count_nonzero(mesh)
    if count < 70:
        return None
    flow = cv2.calcOpticalFlowFarneback(old_gray, new_gray, None, .5, 3, 13, 3, 5, 1.1, 0)
    travel = np.linalg.norm(flow, axis=2)
    moved = mesh & (travel > 1.8) & (travel < 18)
    moved_count = np.count_nonzero(moved)
    fraction = moved_count / count
    change = float(np.median(np.abs(new_gray.astype(float) - old_gray)[mesh]))
    spread = min(np.count_nonzero(moved & (sx * (x - center_x) > 0) & (sy * (y - center_y) > 0))
                 for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)))
    if fraction < .65 or change < 18 or spread < max(10, moved_count * .02):
        return None
    return {'ball_center_px': [center_x, center_y], 'sample_region_px': [x1, y1, x2, y2],
            'moved_bright_feature_fraction': round(float(fraction), 3)}


def _continued_inside(observations, number, goal, fps):
    left, top, right, bottom = goal
    anchor = observations[number]
    last_center = ((anchor[0] + anchor[2]) / 2, (anchor[1] + anchor[3]) / 2)
    minimum_travel = max(1., .05 * min(anchor[2] - anchor[0], anchor[3] - anchor[1]))
    inside = []
    for frame in range(number + 1, number + max(2, round(.4 * fps)) + 1):
        box = observations.get(frame)
        if not box:
            continue
        x1, y1, x2, y2 = box
        if x2 < left or x1 > right or y2 < top or y1 > bottom:
            return []
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        if left < x1 < x2 < right and top < y1 < y2 < bottom and math.dist(last_center, center) > minimum_travel:
            inside.append(frame)
            last_center = center
    if len(inside) >= 2 and inside[-1] - number >= max(2, round(.15 * fps)):
        return inside
    return []


def assess_goal_visual_evidence(video_path, trajectory, goal_entry, metadata, assess_motion):
    """Separate visible net-like motion from metric goal-line measurements."""
    result = {'status': 'INSUFFICIENT_EVIDENCE', 'method': 'localized_mesh_motion_near_observed_ball',
              'evidence': []}
    events = goal_entry.get('events', [])
    if not events:
        return result
    event = events[0]
    fps = metadata['fps']
    lag = max(2, round(.13 * fps))
    stride = max(1, round(.10 * fps))
    start = event['first_inside_frame'] + max(1, round(.07 * fps))
    end = min(metadata['frame_count'] - 1, event['first_inside_frame'] + math.floor(.85 * fps))
    observations = {row['frame_number']: row['ball_bbox'] for row in trajectory
                    if row['source'] == 'yolo' and row['observed'] and (row.get('confidence') or 0) >= .12
                    and row.get('ball_bbox')}
    goal = goal_entry['goal_bbox']
    candidate_frames = {f for f in range(start, end + 1, stride) if f >= lag and f in observations}
    if len(candidate_frames) < 2:
        return result
    before_frames = {f - lag for f in candidate_frames}
    capture = cv2.VideoCapture(str(video_path))
    frames = {}
    samples = []
    try:
        first = min(before_frames)
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for number in range(first, max(candidate_frames) + 1):
            readable, frame = capture.read()
            if not readable:
                break
            if number in before_frames:
                frames[number] = frame
            if number not in candidate_frames:
                continue
            before = number - lag
            evidence = _mesh_motion(frames.pop(before), frame, observations[number],
                                    observations.get(before), goal)
            if not evidence:
                continue
            sample = {**evidence, 'before_frame': before, 'after_frame': number}
            for earlier in samples:
                if earlier['after_frame'] > before:
                    continue
                followup = _continued_inside(observations, number, goal, fps)
                if not followup:
                    break
                pairs = [earlier, sample]
                numbers = [event['outside_frame'], event['confirmation_frame'],
                           *(n for item in pairs for n in (item['before_frame'], item['after_frame'])),
                           followup[0], followup[-1]]
                if assess_motion(numbers).get('status') == 'FIXED_CANDIDATE':
                    return {**result, 'status': 'NET_MOTION_NEAR_BALL', 'evidence': pairs,
                            'continued_inside_frames': followup}
            samples.append(sample)
    finally:
        capture.release()
    return result
