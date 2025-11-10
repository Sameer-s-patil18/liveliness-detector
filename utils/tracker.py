"""
Multi-face tracking utilities
"""
import numpy as np
from scipy.spatial import distance as dist
from collections import OrderedDict

class FaceTracker:
    """
    Track multiple faces across frames
    """
    
    def __init__(self, max_disappeared=30):
        """
        Initialize face tracker
        
        Args:
            max_disappeared: Maximum frames a face can disappear before removal
        """
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
    
    def register(self, centroid, bbox):
        """
        Register a new face
        
        Args:
            centroid: Face centroid (x, y)
            bbox: Bounding box [x, y, w, h]
        """
        self.objects[self.next_object_id] = {
            'centroid': centroid,
            'bbox': bbox
        }
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1
    
    def deregister(self, object_id):
        """Remove a face from tracking"""
        del self.objects[object_id]
        del self.disappeared[object_id]
    
    def update(self, faces):
        """
        Update tracked faces with new detections
        
        Args:
            faces: List of face dictionaries with 'box' key
            
        Returns:
            OrderedDict of tracked objects
        """
        # If no faces detected
        if len(faces) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            return self.objects
        
        # Calculate centroids for new detections
        input_centroids = np.zeros((len(faces), 2), dtype="int")
        input_bboxes = []
        
        for i, face in enumerate(faces):
            x, y, w, h = face['box']
            cX = int(x + w / 2.0)
            cY = int(y + h / 2.0)
            input_centroids[i] = (cX, cY)
            input_bboxes.append([x, y, w, h])
        
        # If no objects are being tracked, register all
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], input_bboxes[i])
        
        else:
            # Match existing objects to new detections
            object_ids = list(self.objects.keys())
            object_centroids = [obj['centroid'] for obj in self.objects.values()]
            
            # Compute distances between objects and input centroids
            D = dist.cdist(np.array(object_centroids), input_centroids)
            
            # Find minimum distance matches
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            
            used_rows = set()
            used_cols = set()
            
            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                
                object_id = object_ids[row]
                self.objects[object_id] = {
                    'centroid': input_centroids[col],
                    'bbox': input_bboxes[col]
                }
                self.disappeared[object_id] = 0
                
                used_rows.add(row)
                used_cols.add(col)
            
            # Check for disappeared objects
            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)
            
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            # Register new faces
            for col in unused_cols:
                self.register(input_centroids[col], input_bboxes[col])
        
        return self.objects
