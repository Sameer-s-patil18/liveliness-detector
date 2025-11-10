"""
Utility modules for face detection and anti-spoofing
"""
from .face_detector import MTCNNDetector
from .antispoofing import AntiSpoofing
from .video_processor import VideoProcessor

__all__ = ['MTCNNDetector', 'AntiSpoofing', 'VideoProcessor']
