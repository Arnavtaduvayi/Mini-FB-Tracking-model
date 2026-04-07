"""Save a handful of annotated frames as PNG images for visual inspection."""

import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from src.detection import PlayerDetector
from src.tracking import PlayerTracker, BALL_TRACK_ID
from src.team_classifier import TeamClassifier
from src.action_classifier import ActionClassifier
from src.field_mapper import FieldMapper
from src.annotator import FrameAnnotator
from src.video_io import VideoReader

FRAMES_TO_SAVE = [0, 30, 60, 90, 120]
OUTPUT_DIR = "output/frames"

config = Config(yolo_model="yolov8n.pt", device="cpu")

print("Loading model...")
detector = PlayerDetector(config)
tracker = PlayerTracker(config)
team_clf = TeamClassifier(config)
action_clf = ActionClassifier(config)
field_mapper = FieldMapper(config)
annotator = FrameAnnotator(config)
field_mapper.load_calibration()

os.makedirs(OUTPUT_DIR, exist_ok=True)

reader = VideoReader(config.input_video_path)
config.video_fps = reader.fps or 30.0

print(f"Video: {reader.resolution[0]}x{reader.resolution[1]} @ {reader.fps:.1f} fps, {reader.frame_count} frames")
print(f"Saving frames: {FRAMES_TO_SAVE}")

for idx, frame in enumerate(reader.frames()):
    if idx > max(FRAMES_TO_SAVE):
        break

    persons, balls = detector.detect(frame)
    active = tracker.update(persons, balls, frame_shape=frame.shape)
    ball_track = tracker.get_track(BALL_TRACK_ID)
    team_labels = team_clf.classify_teams(active, frame)
    if team_clf.is_fitted:
        annotator.set_team_colors(team_clf.get_team_colors())
    actions = action_clf.classify(active, ball_track=ball_track, frame=frame,
                                  pixels_per_yard=field_mapper.pixels_per_yard)
    field_positions = {}
    if field_mapper.is_calibrated:
        for t in active:
            if t.track_id != BALL_TRACK_ID:
                fp = field_mapper.map_point(*t.center)
                if fp:
                    field_positions[t.track_id] = fp

    if idx in FRAMES_TO_SAVE:
        annotated = annotator.annotate(
            frame, tracks=active, team_labels=team_labels,
            actions=actions, ball_track=ball_track,
            field_positions=field_positions or None,
            frame_number=idx,
        )
        path = os.path.join(OUTPUT_DIR, f"frame_{idx:04d}.png")
        cv2.imwrite(path, annotated)
        n_players = sum(1 for t in active if t.track_id != BALL_TRACK_ID and t.is_active)
        print(f"  Saved {path} — {n_players} players detected")

reader.release()
print("Done!")
