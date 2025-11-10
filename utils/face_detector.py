"""
MTCNN face detection wrapper with advanced features
"""
from mtcnn import MTCNN
import cv2
import numpy as np
from config import MTCNN_CONFIDENCE_THRESHOLD

class MTCNNDetector:
    """
    Wrapper class for MTCNN face detection with additional utilities
    """
    
    def __init__(self, confidence_threshold=MTCNN_CONFIDENCE_THRESHOLD):
        """
        Initialize MTCNN detector
        
        Args:
            confidence_threshold: Minimum confidence for face detection
        """
        self.detector = MTCNN()
        self.confidence_threshold = confidence_threshold
    
    def detect_faces(self, image):
        """
        Detect faces in image using MTCNN
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            List of face dictionaries with box, landmarks, confidence
        """
        # Convert BGR to RGB for MTCNN
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        faces = self.detector.detect_faces(rgb_image)
        
        # Filter by confidence threshold
        filtered_faces = [
            face for face in faces 
            if face['confidence'] >= self.confidence_threshold
        ]
        
        return filtered_faces
    
    def extract_face_region(self, image, face_box):
        """
        Extract face region from image given bounding box
        
        Args:
            image: Input image
            face_box: Bounding box [x, y, width, height]
            
        Returns:
            Cropped face region
        """
        x, y, w, h = face_box
        x, y = max(0, x), max(0, y)
        
        # Ensure coordinates are within image bounds
        height, width = image.shape[:2]
        x2 = min(x + w, width)
        y2 = min(y + h, height)
        
        return image[y:y2, x:x2]
    
    def draw_detections(self, image, faces, results=None, show_landmarks=True):
        """
        Draw bounding boxes and landmarks on image
        
        Args:
            image: Input image
            faces: List of detected faces from MTCNN
            results: List of anti-spoofing results (optional)
            show_landmarks: Whether to show facial landmarks
            
        Returns:
            Annotated image
        """
        result_img = image.copy()
        
        for idx, face in enumerate(faces):
            x, y, w, h = face['box']
            x, y = max(0, x), max(0, y)
            
            # Determine color based on anti-spoofing result
            if results and idx < len(results):
                is_real = results[idx]['is_real']
                score = results[idx]['score']
                color = (0, 255, 0) if is_real else (0, 0, 255)
                label = f"{'REAL' if is_real else 'FAKE'}: {score:.3f}"
            else:
                color = (255, 165, 0)  # Orange for detection only
                label = f"Detected: {face['confidence']:.3f}"
            
            # Draw bounding box
            cv2.rectangle(result_img, (x, y), (x+w, y+h), color, 3)
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(result_img, (x, y-35), (x+label_size[0]+10, y), color, -1)
            
            # Draw label text
            cv2.putText(result_img, label, (x+5, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw facial landmarks if enabled
            if show_landmarks and 'keypoints' in face:
                keypoints = face['keypoints']
                landmark_colors = {
                    'left_eye': (255, 0, 0),
                    'right_eye': (255, 0, 0),
                    'nose': (0, 255, 0),
                    'mouth_left': (0, 0, 255),
                    'mouth_right': (0, 0, 255)
                }
                
                for key, point in keypoints.items():
                    landmark_color = landmark_colors.get(key, (255, 255, 0))
                    cv2.circle(result_img, point, 4, landmark_color, -1)
                    cv2.circle(result_img, point, 5, (255, 255, 255), 1)
        
        return result_img
    
    def get_face_count(self, image):
        """
        Get the number of faces in an image
        
        Args:
            image: Input image
            
        Returns:
            Number of detected faces
        """
        faces = self.detect_faces(image)
        return len(faces)
    
    def extract_largest_face(self, image):
        """
        Extract the largest face from image (useful for single-face scenarios)
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (face_region, face_dict) or (None, None) if no face found
        """
        faces = self.detect_faces(image)
        
        if not faces:
            return None, None
        
        # Find largest face by area
        largest_face = max(faces, key=lambda f: f['box'][2] * f['box'][3])
        face_region = self.extract_face_region(image, largest_face['box'])
        
        return face_region, largest_face
