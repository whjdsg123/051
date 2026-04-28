import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from ultralytics import YOLO
from app.utils.config import config


class YOLODetector:
    def __init__(self):
        model_path = config.get('detection.model', 'yolov8n-pose.pt')
        self.device = config.get('detection.device', 'cpu')
        self.confidence_threshold = config.get('detection.confidence_threshold', 0.5)
        self.iou_threshold = config.get('detection.iou_threshold', 0.5)
        
        try:
            self.model = YOLO(model_path)
            print(f"YOLO model loaded successfully: {model_path}")
        except Exception as e:
            print(f"Failed to load YOLO model: {e}")
            self.model = None
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if self.model is None:
            return []
        
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        
        detections = []
        
        for result in results:
            if result.keypoints is not None and result.boxes is not None:
                keypoints_data = result.keypoints.data.cpu().numpy()
                boxes_data = result.boxes.data.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                
                for i in range(len(boxes_data)):
                    box = boxes_data[i]
                    kps = keypoints_data[i]
                    score = scores[i]
                    
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    width = x2 - x1
                    height = y2 - y1
                    
                    detection = {
                        'bbox': (x1, y1, x2, y2),
                        'width': width,
                        'height': height,
                        'confidence': float(score),
                        'keypoints': kps,
                        'width_height_ratio': width / height if height > 0 else 0
                    }
                    
                    detections.append(detection)
        
        return detections
    
    def extract_pose_features(self, detection: Dict[str, Any]) -> Dict[str, Any]:
        features = {}
        keypoints = detection.get('keypoints', [])
        
        if len(keypoints) < 17:
            return features
        
        features['bbox'] = detection['bbox']
        features['width'] = detection['width']
        features['height'] = detection['height']
        features['width_height_ratio'] = detection['width_height_ratio']
        
        nose = keypoints[0]
        left_eye = keypoints[1]
        right_eye = keypoints[2]
        left_ear = keypoints[3]
        right_ear = keypoints[4]
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        left_elbow = keypoints[7]
        right_elbow = keypoints[8]
        left_wrist = keypoints[9]
        right_wrist = keypoints[10]
        left_hip = keypoints[11]
        right_hip = keypoints[12]
        left_knee = keypoints[13]
        right_knee = keypoints[14]
        left_ankle = keypoints[15]
        right_ankle = keypoints[16]
        
        head_points = [nose, left_eye, right_eye, left_ear, right_ear]
        valid_head_points = [p for p in head_points if len(p) >= 2 and p[2] > 0.5]
        
        if valid_head_points:
            head_ys = [p[1] for p in valid_head_points]
            features['head_center_y'] = sum(head_ys) / len(head_ys)
            features['head_min_y'] = min(head_ys)
            features['head_max_y'] = max(head_ys)
        else:
            features['head_center_y'] = detection['bbox'][1] + detection['height'] * 0.2
            features['head_min_y'] = detection['bbox'][1]
            features['head_max_y'] = detection['bbox'][1] + detection['height'] * 0.3
        
        shoulder_points = [left_shoulder, right_shoulder]
        valid_shoulder_points = [p for p in shoulder_points if len(p) >= 2 and p[2] > 0.5]
        
        if valid_shoulder_points:
            shoulder_ys = [p[1] for p in valid_shoulder_points]
            features['shoulder_center_y'] = sum(shoulder_ys) / len(shoulder_ys)
        else:
            features['shoulder_center_y'] = detection['bbox'][1] + detection['height'] * 0.3
        
        hip_points = [left_hip, right_hip]
        valid_hip_points = [p for p in hip_points if len(p) >= 2 and p[2] > 0.5]
        
        if valid_hip_points:
            hip_ys = [p[1] for p in valid_hip_points]
            features['hip_center_y'] = sum(hip_ys) / len(hip_ys)
        else:
            features['hip_center_y'] = detection['bbox'][1] + detection['height'] * 0.6
        
        torso_vertical = features['hip_center_y'] - features['shoulder_center_y']
        torso_horizontal = 0
        
        if len(valid_shoulder_points) >= 2 and len(valid_hip_points) >= 2:
            shoulder_xs = [p[0] for p in valid_shoulder_points]
            hip_xs = [p[0] for p in valid_hip_points]
            torso_horizontal = abs(sum(hip_xs) / len(hip_xs) - sum(shoulder_xs) / len(shoulder_xs))
        
        if torso_vertical > 0:
            features['torso_angle'] = np.degrees(np.arctan2(torso_horizontal, torso_vertical))
        else:
            features['torso_angle'] = 90.0
        
        ankle_points = [left_ankle, right_ankle]
        valid_ankle_points = [p for p in ankle_points if len(p) >= 2 and p[2] > 0.5]
        
        if valid_ankle_points:
            ankle_ys = [p[1] for p in valid_ankle_points]
            features['ankle_center_y'] = sum(ankle_ys) / len(ankle_ys)
        else:
            features['ankle_center_y'] = detection['bbox'][1] + detection['height']
        
        frame_height = detection['height'] if detection['height'] > 0 else 480
        features['head_relative_height'] = features['head_center_y'] / frame_height
        
        if 'ankle_center_y' in features and features['ankle_center_y'] > 0:
            features['head_ankle_distance'] = features['head_center_y'] / features['ankle_center_y']
        else:
            features['head_ankle_distance'] = 0.3
        
        return features
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict[str, Any]], 
                         fall_detections: List[bool] = None) -> np.ndarray:
        if fall_detections is None:
            fall_detections = [False] * len(detections)
        
        for i, detection in enumerate(detections):
            x1, y1, x2, y2 = detection['bbox']
            is_fall = fall_detections[i] if i < len(fall_detections) else False
            
            color = (0, 0, 255) if is_fall else (0, 255, 0)
            label = "FALL" if is_fall else "Standing"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if 'keypoints' in detection:
                keypoints = detection['keypoints']
                for kp in keypoints:
                    if len(kp) >= 3 and kp[2] > 0.5:
                        x, y = int(kp[0]), int(kp[1])
                        cv2.circle(frame, (x, y), 3, color, -1)
        
        return frame
