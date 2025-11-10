"""
Video frame processing utilities for real-time detection
"""
import cv2
import numpy as np
from collections import deque
from .face_detector import MTCNNDetector
from .antispoofing import AntiSpoofing
from config import TEMPORAL_WINDOW_SIZE, ENABLE_TEMPORAL_SMOOTHING
import logging

logger = logging.getLogger(__name__)

class VideoProcessor:
    """
    Process video frames for face detection and anti-spoofing
    """
    
    def __init__(self, confidence_threshold=0.7, enable_temporal=ENABLE_TEMPORAL_SMOOTHING):
        """
        Initialize video processor
        
        Args:
            confidence_threshold: MTCNN confidence threshold
            enable_temporal: Enable temporal smoothing
        """
        self.detector = MTCNNDetector(confidence_threshold)
        self.antispoofing = AntiSpoofing()
        self.enable_temporal = enable_temporal
        self.detection_history = {}  # Per-face detection history
        self.frame_count = 0
        self.stats = {
            'total_frames': 0,
            'faces_detected': 0,
            'real_faces': 0,
            'fake_faces': 0
        }
    
    def _get_face_id(self, face_box, existing_boxes):
        """
        Simple face tracking - match face box to previous frame
        Returns face_id based on position
        """
        x, y, w, h = face_box
        center = (x + w//2, y + h//2)
        
        # Find closest existing face
        min_dist = float('inf')
        matched_id = None
        
        for fid, (prev_box, _) in existing_boxes.items():
            px, py, pw, ph = prev_box
            prev_center = (px + pw//2, py + ph//2)
            
            # Calculate distance
            dist = np.sqrt((center[0] - prev_center[0])**2 + 
                          (center[1] - prev_center[1])**2)
            
            if dist < min_dist and dist < 100:  # Threshold for same face
                min_dist = dist
                matched_id = fid
        
        return matched_id
    
    def process_frame(self, frame, show_landmarks=True):
        """
        Process single video frame with multi-factor anti-spoofing
        
        Args:
            frame: Input video frame (BGR format)
            show_landmarks: Whether to show facial landmarks
            
        Returns:
            Tuple of (annotated_frame, detection_results)
        """
        self.frame_count += 1
        self.stats['total_frames'] += 1
        
        # Detect faces
        faces = self.detector.detect_faces(frame)
        
        if faces:
            self.stats['faces_detected'] += len(faces)
        
        results = []
        current_boxes = {}
        
        for idx, face in enumerate(faces):
            # Extract face region
            face_region = self.detector.extract_face_region(frame, face['box'])
            
            if face_region.size > 0:
                # Simple face tracking for temporal smoothing
                face_id = self._get_face_id(face['box'], current_boxes)
                if face_id is None:
                    face_id = f"face_{idx}_{self.frame_count}"
                
                current_boxes[face_id] = (face['box'], self.frame_count)
                
                # Check liveness with face tracking and multi-factor detection
                is_real, score, details = self.antispoofing.check_liveness(
                    face_region, 
                    face_id=face_id
                )
                
                # Temporal smoothing per face
                if self.enable_temporal:
                    if face_id not in self.detection_history:
                        self.detection_history[face_id] = deque(maxlen=TEMPORAL_WINDOW_SIZE)
                    
                    self.detection_history[face_id].append(is_real)
                    
                    # Smooth result
                    if len(self.detection_history[face_id]) >= 3:
                        smoothed_result = (
                            sum(self.detection_history[face_id]) / 
                            len(self.detection_history[face_id]) > 0.5
                        )
                    else:
                        smoothed_result = is_real
                else:
                    smoothed_result = is_real
                
                # Update statistics
                if smoothed_result:
                    self.stats['real_faces'] += 1
                else:
                    self.stats['fake_faces'] += 1
                
                results.append({
                    'box': face['box'],
                    'is_real': smoothed_result,
                    'score': score,
                    'confidence': face['confidence'],
                    'keypoints': face.get('keypoints', {}),
                    'details': details,
                    'face_id': face_id
                })
        
        # Clean up old face histories (faces that haven't appeared in 30 frames)
        if self.frame_count % 30 == 0:
            self._cleanup_old_faces(current_boxes)
        
        # Draw annotations
        annotated_frame = self.detector.draw_detections(
            frame, faces, results, show_landmarks
        )
        
        # Draw additional info (scores, face IDs)
        for result in results:
            x, y, w, h = result['box']
            
            # Draw score
            score_text = f"{result['score']:.3f}"
            cv2.putText(
                annotated_frame,
                score_text,
                (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            
            # Draw detailed scores if available
            if 'details' in result and result['details']:
                details = result['details']
                
                # Screen artifact indicator
                if details.get('screen_score', 0) > 0.5:
                    cv2.putText(
                        annotated_frame,
                        "SCREEN",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 165, 255),
                        1
                    )
        
        return annotated_frame, results
    
    def _cleanup_old_faces(self, current_boxes):
        """Remove face histories for faces that are no longer visible"""
        current_face_ids = set(current_boxes.keys())
        history_face_ids = set(self.detection_history.keys())
        
        # Remove histories for faces not seen recently
        for face_id in history_face_ids - current_face_ids:
            if face_id in self.detection_history:
                del self.detection_history[face_id]
    
    def reset_stats(self):
        """Reset processing statistics"""
        self.stats = {
            'total_frames': 0,
            'faces_detected': 0,
            'real_faces': 0,
            'fake_faces': 0
        }
        self.detection_history.clear()
    
    def get_stats(self):
        """Get processing statistics"""
        return self.stats.copy()
    
    def get_detailed_stats(self):
        """Get detailed statistics including per-face info"""
        detailed = self.stats.copy()
        detailed['tracked_faces'] = len(self.detection_history)
        detailed['current_frame'] = self.frame_count
        
        return detailed
