"""
Configuration settings for the Deepfake & Liveness Detection System
"""
import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "db" / "reference_faces"
LOGS_PATH = BASE_DIR / "logs"
MODELS_PATH = BASE_DIR / "models" / "saved_models"
ASSETS_PATH = BASE_DIR / "assets"

# Detection settings
MTCNN_CONFIDENCE_THRESHOLD = 0.7
ANTISPOOFING_THRESHOLD = 0.50  # Balanced threshold
ENABLE_TEMPORAL_SMOOTHING = True
TEMPORAL_WINDOW_SIZE = 15 # Reduced for faster response

# Clear decision boundaries
DEFINITELY_REAL_THRESHOLD = 0.65
DEFINITELY_FAKE_THRESHOLD = 0.35

# Video settings
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480
FPS = 30

# Face detection backends available in DeepFace
DETECTOR_BACKENDS = [
    'opencv',
    'ssd',
    'dlib',
    'mtcnn',
    'retinaface',
    'mediapipe'
]

# Create directories if they don't exist
for path in [DB_PATH, LOGS_PATH, MODELS_PATH, ASSETS_PATH]:
    path.mkdir(parents=True, exist_ok=True)
