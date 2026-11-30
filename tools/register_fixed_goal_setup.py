"""Register a measured goal with a calibrated camera and a fixed reference still."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.fixed_goal_setup import register_fixed_setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('id', help='ID for the fixed goal setup')
    parser.add_argument('--camera-profile', required=True, help='ID of an existing camera calibration')
    parser.add_argument('--goal-config', type=Path, required=True, help='JSON goal_plane measured in the reference still')
    parser.add_argument('--reference-image', type=Path, required=True, help='Uncropped image with the goal and 11 m point visible')
    args = parser.parse_args()
    try:
        config = json.loads(args.goal_config.read_text(encoding='utf-8-sig'))
        plane = config.get('goal_plane', config)
        reference = cv2.imdecode(np.frombuffer(args.reference_image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        registered = register_fixed_setup(args.id, args.camera_profile, plane, reference)
    except (OSError, ValueError, AttributeError, cv2.error) as error:
        parser.error(str(error))
    print(json.dumps(registered, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
