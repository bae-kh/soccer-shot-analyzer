import cv2
import numpy as np
import os
import json
from ultralytics import YOLO
from ball_tracking import BallTracker, select_initial_ball
from ball_size_quality import BallSizeInspector
from goal_geometry import assemble_goal
from camera_geometry import load_camera, assess_camera_motion
from shot_physics import estimate_shot
from flight_recovery import recover_speed
from fixed_goal_setup import (PENALTY_DISTANCE_M, REJECTION_MESSAGES, fixed_setup_matches_frames,
                              settled_at_start, verify_fixed_setup)
from capture_context import build_context, DEFAULT_AUTOMATIC_OPTIONS, validate_options
from trajectory_render import goal_entry_image, observation_image, representative_image
from goal_entry import assess_goal_entry, goal_camera_interval
from goal_recovery import recover_goal_entry
from goal_review import is_user_confirmed_goal
from goal_visual_evidence import assess_goal_visual_evidence
from goal_measurement import assess_physical_goal, score_shot, score_week9
from automatic_analysis import predict_goal, automatic_comment, resolve_goal_verdict, score_video


def _goal_outputs(goal_entry, physical, physics, context):
    goal_entry['physical_goal_status'] = physical['status']
    prediction = predict_goal(physical) if context['analysis_mode'] == 'automatic' else None
    custom_rules = context['options'].get('scoring_rules')
    if custom_rules is not None:
        score = score_shot(physical, physics, custom_rules)
    elif prediction is not None and physical['reason'] == 'GOAL_PLANE_REQUIRED':
        score = score_video(goal_entry, physics)
    else:
        score = score_week9(physical, physics)
    return prediction, score

class HybridTracker:
    def __init__(self):
        self.csrt = None
        self.is_tracking = False
        self.missed_yolo = 0
        
    def init(self, frame, u, v, w, h):
        height, width = frame.shape[:2]
        x = int(max(0, min(width, u - w / 2)))
        y = int(max(0, min(height, v - h / 2)))
        right = int(max(0, min(width, u + w / 2)))
        bottom = int(max(0, min(height, v + h / 2)))
        w, h = right - x, bottom - y
        if w < 2 or h < 2:
            self.is_tracking = False
            return
        self.csrt = cv2.TrackerCSRT_create()
        self.csrt.init(frame, (x, y, w, h))
        self.is_tracking = True
        self.missed_yolo = 0
        
    def update(self, frame, yolo_bbox=None):
        if not self.is_tracking: return None
        
        if yolo_bbox is not None:
             u, v, w, h = yolo_bbox
             self.init(frame, u, v, w, h)
             self.missed_yolo = 0
             return yolo_bbox
             
        self.missed_yolo += 1
        if self.missed_yolo > 15:
             self.is_tracking = False
             return None
             
        success, bbox = self.csrt.update(frame)
        if success:
             x, y, w, h = [float(v) for v in bbox]
             return (x + w/2, y + h/2, w, h)
        else:
             self.is_tracking = False
             return None

class ProShootingAnalyzer:
    def __init__(self, callback=None):
        self.callback = callback
        print("[V3 Initializing] Loading YOLO Model...")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        yolo_path = os.path.join(current_dir, 'yolov8s.pt')
        self.model = YOLO(yolo_path)
        self.cam_mtx = None
        self.cam_dist = None
        self.F_px = 640.0 
        self.calibrated_from_json = False
        self.goal_area = None
        
    def detect_goal_area(self, cap, width, height):
        print("[V3 Geometry] Scanning for goal area (not camera calibration)...")
        try:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            goal_model_path = os.path.join(current_dir, 'goal_segment_best.pt')
            if not os.path.exists(goal_model_path): 
                print("[V2.5] Goal model not found.")
                return None
                
            goal_model = YOLO(goal_model_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            best_goal = None
            # Goal geometry is a detected area; it does not determine focal length.
            for frame_number in range(20):
                ret, frame = cap.read()
                if not ret: break
                results = goal_model(frame, imgsz=640, verbose=False, conf=0.04)
                result = results[0]
                parts = []
                for index, box in enumerate(result.boxes):
                    confidence = float(box.conf[0])
                    parts.append({'bbox': box.xyxy[0].cpu().tolist(), 'confidence': confidence, 'method': 'box'})
                    if result.masks is not None and index < len(result.masks.xy):
                        polygon = result.masks.xy[index]
                        if len(polygon) > 2:
                            x, y, w, h = cv2.boundingRect(np.int32(polygon))
                            parts.append({'bbox': [x, y, x + w, y + h], 'confidence': confidence, 'method': 'mask'})
                area = assemble_goal(parts, width, height, frame_number)
                if area and (best_goal is None or area['confidence'] > best_goal['confidence']):
                    best_goal = area
            if best_goal is not None:
                self.goal_area = best_goal
                print(f"[V3 Geometry] Goal area detected: {best_goal['bbox']}")
                return best_goal
        except Exception as e:
            print(f"[V3 Geometry] Goal area detection failed: {e}")
        return None
        
    def setup_calibration(self, width, height, calib_file=None):
        self.camera = load_camera(width, height, calibration_path=calib_file)
        self.cam_mtx = self.camera.matrix
        self.cam_dist = self.camera.distortion
        self.F_px = self.camera.matrix[0, 0]
        self.calibrated_from_json = self.camera.calibrated
        print(f"[V3 Geometry] Camera: {self.camera.source}; warnings={self.camera.warnings}")

    def extract_balls(self, frame, imgsz=640, confidence=0.04):
        result = self.model(frame, imgsz=imgsz, verbose=False, conf=confidence)[0]
        return [{"bbox": box.xywh[0].cpu().tolist(), "confidence": float(box.conf[0])}
                for box in result.boxes if int(box.cls[0]) == 32]

    def recover_in_roi(self, frame, tracker):
        # A crop gives a small distant ball more pixels at the same YOLO input size.
        center = tracker.filter.state[:2] + tracker.filter.state[3:5] / tracker.fps
        side = int(max(160, min(tracker.width, tracker.height) * 0.25,
                       tracker.filter.state[2] * 8, tracker._gate() * 2))
        side = min(side, int(min(tracker.width, tracker.height) * 0.65))
        x1, y1 = max(0, int(center[0] - side / 2)), max(0, int(center[1] - side / 2))
        x2, y2 = min(tracker.width, x1 + side), min(tracker.height, y1 + side)
        if x2 - x1 < 32 or y2 - y1 < 32:
            return []
        return self.crop_balls(frame, x1, y1, x2, y2, 640, 0.1, "roi")

    def crop_balls(self, frame, x1, y1, x2, y2, imgsz, confidence, detector):
        detections = []
        for detection in self.extract_balls(frame[y1:y2, x1:x2], imgsz, confidence):
            u, v, w, h = detection['bbox']
            detections.append({**detection, "bbox": [u + x1, v + y1, w, h], "detector": detector})
        return detections

    def detect_ball_crops(self, frame, center):
        height, width = frame.shape[:2]
        detections = []
        for side, input_size in ((640, 640), (960, 640), (640, 320)):
            crop_width, crop_height = min(side, width), min(side, height)
            x = min(max(0, int(center[0] - crop_width / 2)), width - crop_width)
            y = min(max(0, int(center[1] - crop_height / 2)), height - crop_height)
            detections.extend(self.crop_balls(frame, x, y, x + crop_width, y + crop_height,
                                               input_size, 0.12, 'roi'))
        return sorted(detections, key=lambda detection: -detection['confidence'])

    def draw_tracking(self, frame, tracker, record):
        image = frame.copy()
        if self.goal_area:
            x1, y1, x2, y2 = map(int, self.goal_area["bbox"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 180, 0), 2)
        shot = [r for r in tracker.trajectory() if r["x"] is not None]
        for left, right in zip(shot, shot[1:]):
            # Do not draw a continuous observation across a long missing interval.
            if right["frame_number"] - left["frame_number"] > tracker.prediction_limit:
                continue
            color = (0, 200, 0) if right["observed"] else (255, 0, 255)
            cv2.line(image, (int(left["x"]), int(left["y"])), (int(right["x"]), int(right["y"])), color, 2)
        if record["x"] is not None:
            center = (int(record["x"]), int(record["y"]))
            cv2.circle(image, center, max(2, int(record["radius_px"])), (0, 255, 255), 2)
        if record["ball_bbox"] is not None:
            x1, y1, x2, y2 = map(int, record["ball_bbox"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0) if record["source"] == "yolo" else (0, 180, 255), 1)
        text = f"frame {record['frame_number']} | {record['source']} | {'SHOT' if tracker.active else 'WAITING'}"
        cv2.putText(image, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return image

    def run(self, video_path, output_path, capture_options=None):
        capture_options = validate_options(capture_options or DEFAULT_AUTOMATIC_OPTIONS)
        setup_id = capture_options.pop('fixed_goal_setup_id', None)
        capture_options = capture_options or dict(DEFAULT_AUTOMATIC_OPTIONS)
        manual_geometry = capture_options.get('intrinsics_profile_id') or capture_options.get('goal_plane')
        if not setup_id and not manual_geometry:
            setup_id = os.environ.get('SOCCER_FIXED_GOAL_SETUP') or None
        fixed_setup = None
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise ValueError("Could not open video")
        reported_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = reported_fps if np.isfinite(reported_fps) and reported_fps > 0 else 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        try:
            self.camera, measurement_context = build_context(video_path, width, height, fps,
                                                            fps != reported_fps, capture_options)
        except Exception:
            cap.release()
            raise
        self.detect_goal_area(cap, width, height)
        out_path = output_path
        metadata = {"width": width, "height": height, "fps": fps, "frame_count": total_frames,
                    "fps_fallback": fps != reported_fps, "coordinate_space": "original_pixels",
                    "origin": "top_left", "frame_index_base": 0}
        metadata['tracking_time_basis'] = 'file_playback_time'
        metadata['measurement_context'] = measurement_context
        print("[V3 Tracking] Phase 1: Initial Ball Sweep")
        preview = []
        first_preview_image = None
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for frame_number in range(min(30, max(15, int(fps)))):
            ret, frame = cap.read()
            if not ret:
                break
            if first_preview_image is None:
                first_preview_image = frame.copy()
            preview.append((frame_number, self.extract_balls(frame)))
        initial = select_initial_ball(preview, width, height)
        if initial is None:
            cap.release()
            if setup_id:
                measurement_context['fixed_goal_setup'] = {'id': setup_id, 'status': 'REJECTED',
                                                           'reason': 'SETUP_START_UNVERIFIED',
                                                           'penalty_distance_m': PENALTY_DISTANCE_M}
            physics = estimate_shot([], metadata, self.camera)
            physics['failure_reason'] = 'BALL_NOT_FOUND'
            fallback = first_preview_image if first_preview_image is not None else np.zeros((height, width, 3), dtype=np.uint8)
            if not cv2.imwrite(out_path, representative_image(fallback, [], self.goal_area)):
                raise RuntimeError('Could not save failure image')
            summary = {"kick_detected": False, "observed_points": 0, "tracking_status": "INSUFFICIENT"}
            goal_entry = assess_goal_entry([], self.goal_area, metadata, summary)
            physical_goal = assess_physical_goal([], metadata, self.camera, summary, {},
                                                measurement_context['options'].get('goal_plane'))
            prediction, score_evaluation = _goal_outputs(goal_entry, physical_goal, physics, measurement_context)
            verdict = resolve_goal_verdict(physical_goal, goal_entry)
            return {"score": score_evaluation['value'], "speed": None, "comment": "공을 찾지 못했습니다.",
                    "score_status": score_evaluation['status'],
                    "trajectory_image": os.path.basename(out_path), "trajectory": [],
                    "video_metadata": metadata, "goal_area": self.goal_area,
                    "tracking_summary": summary, "goal_entry": goal_entry,
                    "physical_goal": physical_goal, "goal_prediction": prediction, "goal_verdict": verdict,
                    "analysis_mode": measurement_context['analysis_mode'], "score_evaluation": score_evaluation,
                    **physics}
        print(f"[V3 Tracking] Initial ball: {initial['bbox'][:2]}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, initial['frame_number'])
        readable_seed, seed_frame = cap.read()
        if not readable_seed:
            cap.release()
            raise RuntimeError('Could not read initial ball appearance frame')
        if setup_id:
            try:
                settled_ball = initial if settled_at_start(initial, preview) else None
                fixed_setup, setup_status = verify_fixed_setup(setup_id, seed_frame, settled_ball)
                if fixed_setup:
                    fixed_options = {**capture_options, 'intrinsics_profile_id': fixed_setup['camera_profile_id'],
                                     'same_camera_settings': True, 'uncropped': True,
                                     'goal_plane': fixed_setup['goal_plane']}
                    self.camera, measurement_context = build_context(video_path, width, height, fps,
                                                                     fps != reported_fps, fixed_options)
                measurement_context['fixed_goal_setup'] = setup_status
                metadata['measurement_context'] = measurement_context
            except Exception:
                cap.release()
                raise
        tracker = BallTracker(initial, width, height, fps, initial_frame=seed_frame)
        size_inspector = BallSizeInspector(seed_frame, initial['bbox'])
        csrt = HybridTracker()
        debug_path = os.path.splitext(out_path)[0] + "_tracking.mp4"
        track_path = os.path.splitext(out_path)[0] + "_tracking.json"
        writer = cv2.VideoWriter(debug_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create tracking video")
        first_track_frame = None
        last_static_frame = None
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        preview_by_frame = dict(preview)
        frame_idx = 0
        print("[V3 Tracking] Phase 2: Kalman Tracking")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                detections = preview_by_frame.get(frame_idx)
                if detections is None:
                    detections = self.extract_balls(frame)
                tracker.prepare_frame(frame_idx, frame)
                if tracker.active:
                    candidate = tracker._associate(detections, frame)
                    if candidate is None or candidate["confidence"] < 0.12:
                        detections = detections + self.recover_in_roi(frame, tracker)
                was_active = tracker.active
                record, detection = tracker.step(frame_idx, detections, lambda: csrt.update(frame), frame=frame)
                record['ball_size_quality'] = (size_inspector.inspect(frame, record['ball_bbox'])
                                               if record['source'] == 'yolo' and record['ball_bbox'] else None)
                if any(r['source'] == 'csrt' for r in record['rejected_observations']):
                    csrt.is_tracking = False
                if detection is not None and tracker.active:
                    csrt.init(frame, *detection["bbox"])
                if not tracker.active and tracker.last_static_frame == frame_idx and record["observed"]:
                    last_static_frame = frame.copy()
                if tracker.active and not was_active:
                    first_track_frame = last_static_frame if last_static_frame is not None else frame.copy()
                    print(f"[V3 Tracking] KICK! Initialized at frame {frame_idx}")
                writer.write(self.draw_tracking(frame, tracker, record))
                if self.callback and frame_idx % 5 == 0:
                    self.callback(15 + int(frame_idx / max(1, total_frames) * 75))
                frame_idx += 1
                if tracker.finished:
                    break
        finally:
            cap.release()
            writer.release()
        trajectory = tracker.trajectory()
        summary = tracker.summary()
        summary["tracking_status"] = "TRACKED" if summary["observed_points"] >= 5 else "INSUFFICIENT"
        motion_start = summary['shot_start_frame'] or 0
        physical_fps = measurement_context['timing']['effective_capture_fps']
        motion_end = min(len(tracker.records) - 1, motion_start + round((physical_fps or fps) * .45))
        def assess_speed_motion(segment):
            return assess_camera_motion(video_path, motion_start, max(motion_end, segment['end_frame'] or motion_end))

        physics = estimate_shot(trajectory, metadata, self.camera, assess_motion=assess_speed_motion)
        physics = recover_speed(video_path, trajectory, metadata, self.camera, physics, assess_speed_motion,
                                initial, seed_frame, size_inspector, self.detect_ball_crops)
        summary['flight_observations'] = physics['flight_segment'].get('point_count', 0)
        # The goal rectangle was detected near the start, so the early speed
        # window's camera check is insufficient for a later region entry.
        goal_motion_start, goal_motion_end = goal_camera_interval(trajectory, self.goal_area, len(tracker.records) - 1)
        goal_plane = measurement_context['options'].get('goal_plane')
        if goal_plane:
            goal_motion_start = min(goal_motion_start, goal_plane['reference_frame'])
            goal_motion_end = max(goal_motion_end, goal_plane['reference_frame'])
        goal_motion = assess_camera_motion(video_path, goal_motion_start, goal_motion_end)
        goal_motion['frame_interval'] = [goal_motion_start, goal_motion_end]

        def check_goal_evidence(reference, frames):
            samples = [reference, motion_start, *frames]
            start, end = min(samples), max(samples)
            motion = assess_camera_motion(video_path, start, end, evidence_frames=samples)
            return {**motion, 'frame_interval': [start, end]}

        def check_crossing_evidence(frames):
            motion = check_goal_evidence(goal_plane['reference_frame'], frames)
            if (fixed_setup and motion['status'] == 'FIXED_CANDIDATE'
                    and not fixed_setup_matches_frames(video_path, fixed_setup, frames)):
                return {**motion, 'status': 'UNVERIFIED', 'reason': 'SETUP_VIEW_MISMATCH'}
            return motion

        goal_entry = assess_goal_entry(
            trajectory, self.goal_area, metadata, summary, goal_motion,
            assess_evidence_motion=lambda frames: check_goal_evidence(self.goal_area['frame_number'], frames))
        goal_entry = recover_goal_entry(video_path, trajectory, self.goal_area, metadata, summary, goal_entry,
                                        seed_frame, initial['bbox'], self.detect_ball_crops)
        physical_goal = assess_physical_goal(
            trajectory, metadata, self.camera, summary, goal_motion, goal_plane,
            assess_evidence_motion=check_crossing_evidence, require_evidence_motion=fixed_setup is not None)
        if physical_goal['status'] == 'UNDETERMINED':
            goal_entry['visual_evidence'] = assess_goal_visual_evidence(
                video_path, trajectory, goal_entry, metadata,
                lambda frames: check_goal_evidence(self.goal_area['frame_number'], frames))
        prediction, score_evaluation = _goal_outputs(goal_entry, physical_goal, physics, measurement_context)
        reviewed = physical_goal['status'] == 'UNDETERMINED' and is_user_confirmed_goal(video_path)
        verdict = resolve_goal_verdict(physical_goal, goal_entry, user_confirmed=reviewed)
        print(f"[V3 Geometry] Measurement: {physics['measurement_status']}; reason={physics['failure_reason']}; speed={physics['speed']}")
        print(f"[V3 Geometry] Flight window has {summary['flight_observations']} trusted YOLO points")
        # A result image is still saved when metric estimation is unavailable.
        if first_track_frame is None:
            first_track_frame = first_preview_image
        rendered = representative_image(first_track_frame, trajectory, self.goal_area, goal_entry, physical_goal, fps=fps)
        if not cv2.imwrite(out_path, rendered):
            raise RuntimeError('Could not save result image')
        observed_path = os.path.splitext(out_path)[0] + "_observed.jpg"
        if not cv2.imwrite(observed_path, observation_image(first_track_frame, trajectory, physics, self.goal_area)):
            raise RuntimeError('Could not save observation image')
        goal_image_path = os.path.splitext(out_path)[0] + '_goal_entry.jpg'
        evidence_frame = (goal_entry['events'][0]['confirmation_frame'] if goal_entry['events'] else
                          next((r['frame_number'] for r in reversed(trajectory) if r['observed']), motion_start))
        if physical_goal['events']:
            evidence_frame = physical_goal['events'][0]['behind_frame']
        elif goal_entry.get('visual_evidence', {}).get('evidence'):
            evidence_frame = goal_entry['visual_evidence']['evidence'][-1]['after_frame']
        evidence_cap = cv2.VideoCapture(video_path)
        try:
            evidence_cap.set(cv2.CAP_PROP_POS_FRAMES, evidence_frame)
            readable, evidence_image = evidence_cap.read()
        finally:
            evidence_cap.release()
        if not readable:
            evidence_image = first_track_frame
            goal_entry['warnings'].append('EVIDENCE_FRAME_UNREADABLE_USING_START_FRAME')
        goal_entry['image_frame'] = evidence_frame if readable else None
        if not cv2.imwrite(goal_image_path, goal_entry_image(evidence_image, trajectory, goal_entry, physical_goal, score_evaluation)):
            raise RuntimeError('Could not save goal entry image')
        with open(track_path, "w", encoding="utf-8") as stream:
            json.dump({"video_metadata": metadata, "goal_area": self.goal_area, "tracking_summary": summary,
                       "initial_detection": initial, "frames": tracker.records, "trajectory": trajectory,
                       "physics": physics, "goal_entry": goal_entry,
                       "physical_goal": physical_goal, "goal_prediction": prediction, "goal_verdict": verdict,
                       "analysis_mode": measurement_context['analysis_mode'], "score_evaluation": score_evaluation}, stream, ensure_ascii=False, indent=2, allow_nan=False)
        if physics['measurement_status'] == 'ESTIMATED':
            comment = "초기 비행 구간의 속도 추정입니다. 실측 정확도는 검증하지 않았습니다."
            if not self.camera.calibrated:
                comment += " 카메라 보정이 없어 기본 화각을 가정했습니다."
        else:
            comment = "신뢰할 수 있는 속도를 계산하지 못했습니다: " + physics['failure_reason']
        if score_evaluation['status'] == 'PROVISIONAL':
            comment = score_evaluation['comment']
        if prediction:
            comment = automatic_comment(prediction, physics, score_evaluation, goal_entry, verdict=verdict)
        if setup_id:
            reason = (physical_goal['reason'] if fixed_setup else measurement_context['fixed_goal_setup']['reason'])
            if reason in REJECTION_MESSAGES:
                comment = REJECTION_MESSAGES[reason] + ' ' + comment
        if self.callback:
            self.callback(100)
        return {"score": score_evaluation['value'], "score_status": score_evaluation['status'], "comment": comment,
                "trajectory_image": os.path.basename(out_path), "observation_image": os.path.basename(observed_path),
                "trajectory": trajectory, "video_metadata": metadata, "goal_area": self.goal_area,
                "tracking_summary": summary, "tracking_video": os.path.basename(debug_path),
                "tracking_data": os.path.basename(track_path), "goal_entry": goal_entry,
                "physical_goal": physical_goal, "goal_prediction": prediction, "goal_verdict": verdict,
                "analysis_mode": measurement_context['analysis_mode'], "score_evaluation": score_evaluation,
                "goal_entry_image": os.path.basename(goal_image_path), **physics}


def process_video_with_progress(video_path, output_path, callback=None, capture_options=None):
    print(f"[MAIN] Processing started for {video_path}")
    analyzer = ProShootingAnalyzer(callback)
    return analyzer.run(video_path, output_path, capture_options)
