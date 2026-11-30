"""Render the public trajectory image and raw diagnostic views."""
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

if __package__:
    from .goal_measurement import goal_crossing_event
else:
    from goal_measurement import goal_crossing_event


OBSERVATION_COLORS = {'yolo': (154, 242, 94), 'csrt': (104, 187, 255)}
INTERPOLATION_COLOR = (181, 239, 192)
GOAL_COLOR = (255, 195, 55)
CROSSING_COLOR = (255, 245, 110)
CANDIDATE_COLOR = (235, 110, 255)
WHITE = (255, 255, 255)
OUTLINE = (16, 20, 24)


def _observed_runs(trajectory, end_frame):
    run = []
    for row in trajectory:
        if end_frame is not None and row['frame_number'] > end_frame:
            break
        if (not row.get('observed') or row.get('source') not in OBSERVATION_COLORS
                or row.get('raw_center') is None):
            continue
        if run and row['frame_number'] != run[-1]['frame_number'] + 1:
            yield run
            run = []
        run.append(row)
    if run:
        yield run


def _smooth_centers(run, max_shift, pinned_frame):
    points = np.array([row['raw_center'] for row in run], dtype=float)
    if len(points) < 3:
        return points
    # A five-frame binomial window damps small zigzags. Cap how far it can move an observation.
    padded = np.pad(points, ((2, 2), (0, 0)), mode='edge')
    weights = (1, 4, 6, 4, 1)
    smoothed = sum(weight * padded[i:i + len(points)] for i, weight in enumerate(weights)) / 16
    offset = smoothed[1:-1] - points[1:-1]
    steps = np.diff(points, axis=0)
    travel = np.linalg.norm(steps, axis=1)
    turn = ((np.minimum(travel[:-1], travel[1:]) > max_shift)
            & (np.sum(steps[:-1] * steps[1:], axis=1) < -.5 * travel[:-1] * travel[1:]))
    pinned = np.array([row['frame_number'] == pinned_frame for row in run[1:-1]])
    offset[turn | pinned] = 0
    length = np.linalg.norm(offset, axis=1, keepdims=True)
    points[1:-1] += offset * (max_shift / np.maximum(max_shift, length))
    return points


def _curve_segments(points):
    """Interpolate within each smoothed observation interval, retaining all anchors."""
    distances = np.r_[0., np.cumsum(np.maximum(np.linalg.norm(np.diff(points, axis=0), axis=1), 1e-6))]
    curve = PchipInterpolator(distances, points, axis=0)
    segments = []
    for left, right in zip(distances, distances[1:]):
        sample_count = min(24, max(3, int((right - left) / 3) + 2))
        samples = np.linspace(left, right, sample_count)
        segments.append(curve(samples))
    return segments


def _draw_trail(image, run, points, stroke, candidate_frame):
    if len(points) == 1:
        center = tuple(np.rint(points[0]).astype(int))
        cv2.circle(image, center, max(1, stroke // 2), OBSERVATION_COLORS[run[0]['source']], -1, cv2.LINE_AA)
        return
    # Subpixel drawing avoids a stepped edge when the final JPG is resized.
    segments = [np.rint(segment * 16).astype(np.int32) for segment in _curve_segments(points)]
    # Keep the run after the screen candidate visible with a thinner stroke.
    split = len(points) - 1
    if candidate_frame is not None:
        split = max(0, min(split, candidate_frame - run[0]['frame_number']))
    for start, end, width in ((0, split, stroke), (split, len(points) - 1, max(1, stroke // 2))):
        if start == end:
            continue
        path = np.concatenate(segments[start:end])
        cv2.polylines(image, [path], False, OUTLINE, width + 2, cv2.LINE_AA, shift=4)
        for index in range(start + 1, end + 1):
            cv2.polylines(image, [segments[index - 1]], False,
                          OBSERVATION_COLORS[run[index]['source']], width, cv2.LINE_AA, shift=4)


def _draw_direction(image, points, stroke):
    """Place one arrow along a continuous observed path, using its temporal direction."""
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if lengths[-1] < stroke * 18:
        return
    midpoint = lengths[-1] * .5
    sample = np.array([midpoint - stroke * 2, midpoint + stroke * 2])
    base, tip = np.column_stack([np.interp(sample, lengths, axis) for axis in points.T])
    direction = tip - base
    norm = np.linalg.norm(direction)
    if norm < stroke:
        return
    direction /= norm
    normal = np.array([-direction[1], direction[0]])
    back = tip - direction * stroke * 3
    head = np.rint([back + normal * stroke * 1.5, tip, back - normal * stroke * 1.5]).astype(np.int32)
    cv2.polylines(image, [head], False, OUTLINE, stroke + 1, cv2.LINE_AA)
    cv2.polylines(image, [head], False, WHITE, max(1, stroke // 2), cv2.LINE_AA)


def _draw_gap(image, left, right, missing_frames, fps, stroke):
    start, end = left[-1], right[0]
    chord = end - start
    distance = np.linalg.norm(chord)
    if (missing_frames / fps > .15
            or not stroke * 2 <= distance <= .14 * np.hypot(*image.shape[:2])):
        return

    def tangent(step):
        length = np.linalg.norm(step)
        if length == 0 or np.dot(step, chord) < .5 * length * distance:
            return chord / 3
        return step * (distance / (3 * length))

    control_start = start + tangent(start - left[-2] if len(left) > 1 else chord)
    control_end = end - tangent(right[1] - end if len(right) > 1 else chord)
    t = np.linspace(0., 1., 40)[:, None]
    curve = ((1 - t)**3 * start + 3 * (1 - t)**2 * t * control_start
             + 3 * (1 - t) * t**2 * control_end + t**3 * end)
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    dash_count = max(2, round(lengths[-1] / (stroke * 6)))
    period = lengths[-1] / (dash_count - .35)
    for first in np.arange(dash_count) * period:
        samples = np.linspace(first, first + .65 * period, 6)
        points = np.column_stack([np.interp(samples, lengths, axis) for axis in curve.T])
        pixels = np.rint(points).astype(np.int32)
        cv2.polylines(image, [pixels], False, OUTLINE, max(2, stroke), cv2.LINE_AA)
        cv2.polylines(image, [pixels], False, INTERPOLATION_COLOR, max(1, round(stroke * .6)), cv2.LINE_AA)


def representative_image(frame, trajectory, goal_area=None, goal_entry=None, physical_goal=None, *, fps=30.):
    """Draw a display-only trail on the kick frame, ending at a measured crossing when available."""
    image = frame.copy()
    physical = physical_goal or {}
    crossing = goal_crossing_event(physical)
    end_frame = crossing['behind_frame'] if crossing else None
    entry_events = (goal_entry or {}).get('events', [])
    candidate = entry_events[0] if entry_events and crossing is None else None
    if candidate and goal_entry.get('camera_motion_scope') == 'entry_evidence':
        end_frame = candidate['confirmation_frame']
    pinned_frame = candidate['first_inside_frame'] if candidate else None
    stroke = max(2, round(image.shape[1] / 360))
    radius = max(3, round(stroke * 1.6))
    marker_width = max(1, stroke // 2)

    plane = physical.get('plane')
    if plane:
        corners = np.rint(plane['config']['corners_px']).astype(np.int32)
        cv2.polylines(image, [corners], True, CROSSING_COLOR, max(1, stroke // 2), cv2.LINE_AA)
    elif goal_area and (goal_entry or {}).get('reason') != 'CAMERA_MOVING':
        x1, y1, x2, y2 = map(round, goal_area['bbox'])
        length = max(1, round(.15 * min(x2 - x1, y2 - y1)))
        for x, dx in ((x1, length), (x2, -length)):
            for y, dy in ((y1, length), (y2, -length)):
                cv2.polylines(image, [np.array([(x + dx, y), (x, y), (x, y + dy)], dtype=np.int32)],
                              False, GOAL_COLOR, marker_width, cv2.LINE_AA)

    first = last = None
    direction_path = None
    direction_length = 0.
    previous_points = previous_frame = None
    for run in _observed_runs(trajectory, end_frame):
        points = _smooth_centers(run, stroke * 1.5, pinned_frame)
        if previous_points is not None:
            _draw_gap(image, previous_points, points, run[0]['frame_number'] - previous_frame - 1, fps, stroke)
        previous_points, previous_frame = points, run[-1]['frame_number']
        pixels = np.rint(points).astype(np.int32)
        _draw_trail(image, run, points, stroke, pinned_frame)
        direction_points = points if pinned_frame is None else points[:max(0, pinned_frame - run[0]['frame_number'] + 1)]
        if len(direction_points) > 1:
            length = np.linalg.norm(np.diff(direction_points, axis=0), axis=1).sum()
            if length > direction_length:
                direction_path = direction_points
                direction_length = length
        if first is None:
            first = pixels[0]
        last = pixels[-1]

    if direction_path is not None:
        _draw_direction(image, np.concatenate(_curve_segments(direction_path)), stroke)
    if first is not None:
        if not np.array_equal(first, last):
            x, y = last
            upper, lower = (x - radius, y - radius), (x + radius, y + radius)
            cv2.rectangle(image, upper, lower, OUTLINE, marker_width + 2, cv2.LINE_AA)
            cv2.rectangle(image, upper, lower, CROSSING_COLOR if crossing else WHITE, marker_width, cv2.LINE_AA)
        cv2.circle(image, first, radius, OUTLINE, marker_width + 2, cv2.LINE_AA)
        cv2.circle(image, first, radius, WHITE, marker_width, cv2.LINE_AA)
    if candidate:
        point = tuple(map(round, candidate['entry_image_position']))
        cv2.circle(image, point, radius + marker_width, OUTLINE, marker_width + 2, cv2.LINE_AA)
        cv2.circle(image, point, radius + marker_width, CANDIDATE_COLOR, marker_width, cv2.LINE_AA)
    return image


def draw_observations(image, trajectory, start_frame=None, end_frame=None):
    last = None
    colors = {'yolo': (0, 220, 0), 'csrt': (0, 180, 255), 'kalman_prediction': (230, 0, 230)}
    for row in trajectory:
        if start_frame is not None and row['frame_number'] < start_frame:
            continue
        if end_frame is not None and row['frame_number'] > end_frame:
            break
        center = row.get('raw_center') if row.get('observed') else None
        if center is None and row['source'] == 'kalman_prediction' and row['x'] is not None:
            center = [row['x'], row['y']]
        if center is None or row['source'] not in colors:
            last = None
            continue
        point = tuple(round(v) for v in center)
        color = colors[row['source']]
        if last is not None and row['frame_number'] == last[0] + 1:
            cv2.line(image, last[1], point, color, 3, cv2.LINE_AA)
        cv2.circle(image, point, 4, color, -1, cv2.LINE_AA)
        last = row['frame_number'], point
    return image


def observation_image(frame, trajectory, physics, goal_area=None):
    image = frame.copy()
    segment = physics['flight_segment']
    draw_observations(image, trajectory, trajectory[0]['frame_number'] if trajectory else None, segment.get('end_frame'))
    if goal_area:
        x1, y1, x2, y2 = map(round, goal_area['bbox'])
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 170, 0), 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(.5, min(1.0, image.shape[1] / 1600))
    lines = ['OBSERVATIONS: YOLO green | CSRT orange | PRED magenta',
             f"EARLY WINDOW: {segment.get('start_frame')} - {segment.get('end_frame')} frames"]
    for index, line in enumerate(lines):
        location = (20, round((35 + index * 32) * scale))
        cv2.putText(image, line, location, font, .65 * scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(image, line, location, font, .65 * scale, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def goal_entry_image(frame, trajectory, assessment, physical=None, score=None):
    """Whole observed path and evidence on an original frame, with no extrapolation."""
    image = frame.copy()
    end = None
    visual = assessment.get('visual_evidence', {}).get('evidence', [])
    if physical and physical.get('camera_motion_scope') == 'crossing_evidence':
        end = physical['events'][0]['behind_frame']
    elif visual:
        end = visual[-1]['after_frame']
    elif assessment.get('camera_motion_scope') == 'entry_evidence':
        end = assessment['events'][0]['confirmation_frame']
    draw_observations(image, [r for r in trajectory if r.get('observed')
                              and (end is None or r['frame_number'] <= end)])
    if assessment.get('goal_bbox'):
        x1, y1, x2, y2 = map(round, assessment['goal_bbox'])
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 170, 0), 2)
    for event in assessment['events']:
        point = tuple(round(v) for v in event['entry_image_position'])
        cv2.circle(image, point, 12, (255, 80, 255), 3, cv2.LINE_AA)
        cv2.putText(image, f"candidate f{event['first_inside_frame']}", (point[0] + 15, point[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 80, 255), 2, cv2.LINE_AA)
    if physical and physical.get('plane'):
        corners = physical['plane']['config']['corners_px']
        cv2.polylines(image, [np.rint(corners).astype(np.int32)], True, (255, 255, 0), 3)
        for event in physical['events']:
            row = next((r for r in trajectory if r['frame_number'] == event['behind_frame']), None)
            if row and row.get('raw_center'):
                point = tuple(round(v) for v in row['raw_center'])
                cv2.circle(image, point, 14, (255, 255, 0), 3, cv2.LINE_AA)
    verdict = physical['status'] if physical else 'UNDETERMINED'
    score_status = score['status'] if score else 'NOT_EVALUATED'
    lines = [f"GOAL REGION: {assessment['status']} | {assessment['reason']}",
             'OBSERVED PATH: YOLO green | CSRT orange | NO PREDICTIONS',
             f'PHYSICAL GOAL: {verdict} | SCORE: {score_status} | ACCURACY UNVERIFIED']
    if visual and assessment.get('image_frame') == visual[-1]['after_frame']:
        x1, y1, x2, y2 = visual[-1]['sample_region_px']
        center = tuple(round(p) for p in visual[-1]['ball_center_px'])
        cv2.rectangle(image, (x1, y1), (x2, y2), (80, 240, 190), 3, cv2.LINE_AA)
        cv2.circle(image, center, 12, (80, 240, 190), 3, cv2.LINE_AA)
        lines.append(f"VISIBLE NET MOTION NEAR BALL | f{visual[-1]['before_frame']}-{visual[-1]['after_frame']}")
    scale = max(.5, min(1., image.shape[1] / 1600))
    for i, line in enumerate(lines):
        location = (15, round((30 + i * 30) * scale))
        cv2.putText(image, line, location, cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(image, line, location, cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, (255, 255, 255), 2, cv2.LINE_AA)
    return image
