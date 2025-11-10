"""
Anti-spoofing detection - Sweet Spot (Goldilocks Version)
"""
from deepface import DeepFace
import numpy as np
import cv2
from collections import deque
from config import ANTISPOOFING_THRESHOLD
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AntiSpoofing:
    """
    Sweet spot anti-spoofing - balanced for both real faces and fake detection
    """
    
    def __init__(self, threshold=ANTISPOOFING_THRESHOLD):
        self.base_threshold = 0.47  # Right in the middle
        self.score_history = {}
        self.state = {}
        self.confidence_counter = {}
        
    def preprocess_face(self, face_image):
        """Enhance face image quality"""
        try:
            if face_image.shape[0] < 80 or face_image.shape[1] < 80:
                face_image = cv2.resize(face_image, (100, 100))
            
            lab = cv2.cvtColor(face_image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            return enhanced
        except:
            return face_image
    
    def detect_screen_artifacts(self, face_image):
        """
        Balanced screen/photo detection
        """
        try:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            
            # 1. Texture variance
            variance = np.var(gray)
            
            # 2. Sharpness
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            sharpness = np.var(laplacian)
            
            # 3. Moiré patterns
            fft = np.fft.fft2(gray)
            fft_shift = np.fft.fftshift(fft)
            magnitude = np.abs(fft_shift)
            h, w = magnitude.shape
            center = magnitude[h//4:3*h//4, w//4:3*w//4]
            pattern = np.std(center) / (np.mean(magnitude) + 1e-6)
            
            # 4. Color variance
            color_var = 0
            if len(face_image.shape) == 3:
                hsv = cv2.cvtColor(face_image, cv2.COLOR_BGR2HSV)
                color_var = np.var(hsv[:, :, 1])
            
            # SWEET SPOT SCORING
            screen_score = 0.0
            
            # Balanced texture check
            if variance < 240:
                screen_score += 0.33
            elif variance < 430:
                screen_score += 0.19
            
            # Balanced sharpness check
            if sharpness < 58:
                screen_score += 0.29
            elif sharpness < 105:
                screen_score += 0.16
            
            # Moiré detection
            if pattern > 0.52:
                screen_score += 0.29
            
            # Color check
            if color_var < 115:
                screen_score += 0.13
            
            logger.debug(f"Screen detection: var={variance:.0f}, sharp={sharpness:.0f}, "
                        f"pattern={pattern:.3f}, color={color_var:.0f}, score={screen_score:.3f}")
            
            return min(screen_score, 1.0)
            
        except Exception as e:
            logger.error(f"Screen detection error: {e}")
            return 0.0
    
    def check_liveness(self, face_image, face_id=0):
        """
        Sweet spot liveness check
        """
        try:
            if face_image is None or face_image.size == 0:
                return True, 0.5, {}
            
            if face_image.shape[0] < 50 or face_image.shape[1] < 50:
                return True, 0.5, {}
            
            # Enhance
            enhanced_face = self.preprocess_face(face_image)
            
            # DeepFace
            result = DeepFace.extract_faces(
                img_path=enhanced_face,
                anti_spoofing=True,
                detector_backend='skip',
                enforce_detection=False,
                align=True
            )
            
            deepface_score = 0.5
            if result and len(result) > 0:
                deepface_score = result[0].get('antispoof_score', 0.5)
            
            # Screen artifacts
            screen_score = self.detect_screen_artifacts(face_image)
            
            # Combined score - BALANCED
            final_score = deepface_score
            
            # Balanced penalty for screen artifacts
            if screen_score > 0.62:
                final_score = min(deepface_score * 0.76, 0.43)
            elif screen_score > 0.42:
                final_score = deepface_score - 0.17
            
            # Modest boost for clear real faces
            if deepface_score > 0.68 and screen_score < 0.28:
                final_score = min(deepface_score + 0.06, 1.0)
            
            final_score = max(0.0, min(1.0, final_score))
            
            # Initialize tracking
            if face_id not in self.score_history:
                self.score_history[face_id] = deque(maxlen=11)  # Middle length
                self.state[face_id] = None  # Start neutral
                self.confidence_counter[face_id] = 0
            
            self.score_history[face_id].append(final_score)
            
            # Weighted averaging
            recent_scores = list(self.score_history[face_id])
            if len(recent_scores) >= 5:
                weights = np.linspace(0.65, 1.0, len(recent_scores))
                avg_score = np.average(recent_scores, weights=weights)
            else:
                avg_score = np.mean(recent_scores)
            
            # DECISION LOGIC - PERFECTLY BALANCED
            
            # Instant fake for strong evidence
            if screen_score > 0.72 or (screen_score > 0.57 and avg_score < 0.40):
                is_real = False
                self.state[face_id] = 'FAKE'
                self.confidence_counter[face_id] = 0
                
            # Fake detection - balanced evidence required
            elif avg_score < 0.41:
                self.confidence_counter[face_id] += 1
                if self.confidence_counter[face_id] >= 4:
                    is_real = False
                    self.state[face_id] = 'FAKE'
                else:
                    is_real = self.state[face_id] != 'FAKE'
                    
            # Moderate scores - check screen with balanced threshold
            elif avg_score < 0.51:
                if screen_score > 0.47:
                    self.confidence_counter[face_id] += 1
                    if self.confidence_counter[face_id] >= 3:  # Quick fake if screen detected
                        is_real = False
                        self.state[face_id] = 'FAKE'
                    else:
                        is_real = self.state[face_id] != 'FAKE'
                else:
                    is_real = self.state[face_id] != 'FAKE'
                    self.confidence_counter[face_id] = max(0, self.confidence_counter[face_id] - 1)
                
            # High scores - real
            else:
                self.confidence_counter[face_id] += 1
                if self.confidence_counter[face_id] >= 3:
                    is_real = True
                    self.state[face_id] = 'REAL'
                else:
                    is_real = self.state[face_id] == 'REAL'
            
            details = {
                'deepface_score': deepface_score,
                'screen_score': screen_score,
                'final_score': final_score,
                'avg_score': avg_score,
                'state': self.state[face_id],
                'counter': self.confidence_counter[face_id]
            }
            
            logger.info(f"Face {face_id}: {'REAL' if is_real else 'FAKE'} "
                       f"(deep: {deepface_score:.3f}, screen: {screen_score:.3f}, "
                       f"avg: {avg_score:.3f}, state: {self.state[face_id]}, cnt: {self.confidence_counter[face_id]})")
            
            return is_real, avg_score, details
        
        except Exception as e:
            logger.error(f"Anti-spoofing error: {str(e)}")
            return True, 0.5, {}
    
    def batch_check(self, face_images):
        """Check multiple faces"""
        results = []
        for idx, face_img in enumerate(face_images):
            is_real, score, details = self.check_liveness(face_img, face_id=idx)
            results.append({
                'is_real': is_real,
                'score': score,
                'face_index': idx,
                'details': details
            })
        return results
    
    def analyze_face_detailed(self, face_image):
        """Detailed analysis"""
        try:
            is_real, spoof_score, details = self.check_liveness(face_image)
            
            analysis = DeepFace.analyze(
                img_path=face_image,
                actions=['age', 'gender', 'emotion', 'race'],
                enforce_detection=False,
                silent=True
            )
            
            return {
                'is_real': is_real,
                'antispoof_score': spoof_score,
                'details': details,
                'age': analysis[0].get('age', 'Unknown'),
                'gender': analysis[0].get('dominant_gender', 'Unknown'),
                'emotion': analysis[0].get('dominant_emotion', 'Unknown'),
                'race': analysis[0].get('dominant_race', 'Unknown')
            }
        except Exception as e:
            logger.error(f"Detailed analysis error: {e}")
            return {
                'is_real': True,
                'antispoof_score': 0.5,
                'error': str(e)
            }
    
    def reset(self):
        """Reset history"""
        self.score_history.clear()
        self.state.clear()
        self.confidence_counter.clear()
