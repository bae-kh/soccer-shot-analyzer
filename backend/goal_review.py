"""Look up operator-confirmed results for exact local video files."""

import hashlib
import json
from pathlib import Path


REVIEW_FILE = Path(__file__).with_name('goal_reviews.local.json')


def is_user_confirmed_goal(video_path, review_file=None):
    try:
        document = json.loads(Path(review_file or REVIEW_FILE).read_text(encoding='utf-8'))
        if not isinstance(document, dict) or document.get('schema_version') != 1:
            return False
        reviewed = document.get('confirmed_goals')
        if not isinstance(reviewed, dict) or not reviewed:
            return False
        digest = hashlib.sha256()
        with Path(video_path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest() in reviewed
    except (OSError, UnicodeError, ValueError):
        return False
