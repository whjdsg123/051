import os
import cv2
import numpy as np
import threading
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from app.utils.config import config


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelManager:
    MODELS_DIR = Path(__file__).parent.parent.parent / "models"
    
    AVAILABLE_MODELS = {
        'yolov8n-pose.pt': {
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt',
            'description': 'YOLOv8 Nano - 最快，适合实时检测',
            'size_mb': 6.5
        },
        'yolov8s-pose.pt': {
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-pose.pt',
            'description': 'YOLOv8 Small - 平衡速度和精度',
            'size_mb': 22.8
        },
        'yolov8m-pose.pt': {
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-pose.pt',
            'description': 'YOLOv8 Medium - 更高精度',
            'size_mb': 52.4
        },
        'yolov8l-pose.pt': {
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l-pose.pt',
            'description': 'YOLOv8 Large - 最高精度',
            'size_mb': 83.7
        },
        'yolov8x-pose.pt': {
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-pose.pt',
            'description': 'YOLOv8 XLarge - 最大模型',
            'size_mb': 130.4
        }
    }
    
    def __init__(self):
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._download_lock = threading.Lock()
    
    def get_model_path(self, model_name: str) -> Path:
        model_path = self.MODELS_DIR / model_name
        
        if model_path.exists():
            return model_path
        
        if model_name in self.AVAILABLE_MODELS:
            return self._download_model(model_name)
        
        if Path(model_name).exists():
            return Path(model_name)
        
        raise FileNotFoundError(f"Model {model_name} not found and not available for download")
    
    def _download_model(self, model_name: str) -> Path:
        with self._download_lock:
            model_path = self.MODELS_DIR / model_name
            
            if model_path.exists():
                return model_path
            
            if model_name not in self.AVAILABLE_MODELS:
                raise ValueError(f"Model {model_name} not available for download")
            
            model_info = self.AVAILABLE_MODELS[model_name]
            url = model_info['url']
            
            logger.info(f"Downloading {model_name} ({model_info['size_mb']} MB)...")
            logger.info(f"Description: {model_info['description']}")
            
            try:
                import urllib.request
                
                def progress_callback(block_num, block_size, total_size):
                    downloaded = block_num * block_size
                    percent = min(100, downloaded * 100 / total_size)
                    if percent % 10 == 0:
                        logger.info(f"Download progress: {percent:.0f}%")
                
                urllib.request.urlretrieve(
                    url, 
                    str(model_path),
                    reporthook=progress_callback
                )
                
                logger.info(f"✓ Model {model_name} downloaded successfully to {model_path}")
                return model_path
                
            except Exception as e:
                logger.error(f"Failed to download model {model_name}: {e}")
                raise
    
    def list_available_models(self) -> Dict[str, Dict[str, Any]]:
        return self.AVAILABLE_MODELS.copy()
    
    def list_downloaded_models(self) -> List[str]:
        return [f.name for f in self.MODELS_DIR.glob('*.pt')]
    
    def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        if model_name in self.AVAILABLE_MODELS:
            info = self.AVAILABLE_MODELS[model_name].copy()
            model_path = self.MODELS_DIR / model_name
            info['downloaded'] = model_path.exists()
            if model_path.exists():
                info['local_path'] = str(model_path)
                info['file_size_mb'] = round(model_path.stat().st_size / (1024 * 1024), 2)
            return info
        return None
    
    def delete_model(self, model_name: str) -> bool:
        model_path = self.MODELS_DIR / model_name
        if model_path.exists():
            model_path.unlink()
            logger.info(f"Model {model_name} deleted")
            return True
        return False


model_manager = ModelManager()


class YOLODetector:
    def __init__(self):
        self.model = None
        self._model_path = None
        self._lock = threading.Lock()
        self._load_model()
    
    def _load_model(self):
        with self._lock:
            try:
                from ultralytics import YOLO
                
                model_name = config.get('detection.model', 'yolov8n-pose.pt')
                self.device = config.get('detection.device', 'cpu')
                self.confidence_threshold = config.get('detection.confidence_threshold', 0.5)
                self.iou_threshold = config.get('detection.iou_threshold', 0.5)
                
                try:
                    self._model_path = model_manager.get_model_path(model_name)
                    logger.info(f"Loading model from: {self._model_path}")
                except Exception as e:
                    logger.warning(f"Using Ultralytics auto-download for {model_name}: {e}")
                    self._model_path = model_name
                
                self.model = YOLO(self._model_path)
                
                if self.device == 'cuda':
                    try:
                        import torch
                        if torch.cuda.is_available():
                            self.model.to('cuda')
                            logger.info("Model loaded on CUDA GPU")
                        else:
                            logger.warning("CUDA requested but not available, using CPU")
                            self.device = 'cpu'
                    except ImportError:
                        logger.warning("Torch not available, using CPU")
                        self.device = 'cpu'
                else:
                    logger.info("Model loaded on CPU")
                
                model_info = model_manager.get_model_info(model_name)
                if model_info:
                    logger.info(f"Model info: {model_info.get('description', model_name)}")
                
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
                self.model = None
                self._model_path = None
    
    def reload_model(self, model_name: str = None, device: str = None):
        if model_name:
            config._config.setdefault('detection', {})['model'] = model_name
        if device:
            config._config.setdefault('detection', {})['device'] = device
        
        self._load_model()
        return self.model is not None
    
    def is_model_loaded(self) -> bool:
        return self.model is not None
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            'loaded': self.model is not None,
            'model_path': str(self._model_path) if self._model_path else None,
            'device': self.device,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold
        }
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if self.model is None:
            return []
        
        with self._lock:
            try:
                results = self.model(
                    frame,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    device=self.device,
                    verbose=False
                )
            except Exception as e:
                logger.error(f"Detection error: {e}")
                return []
        
        detections = []
        
        for result in results:
            if result.keypoints is not None and result.boxes is not None:
                try:
                    keypoints_data = result.keypoints.data.cpu().numpy()
                    boxes_data = result.boxes.data.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy() if result.boxes.cls is not None else [0] * len(boxes_data)
                    
                    for i in range(len(boxes_data)):
                        if len(classes) > i and int(classes[i]) != 0:
                            continue
                        
                        box = boxes_data[i]
                        kps = keypoints_data[i]
                        score = scores[i]
                        
                        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                        width = x2 - x1
                        height = y2 - y1
                        
                        if width <= 0 or height <= 0:
                            continue
                        
                        detection = {
                            'bbox': (x1, y1, x2, y2),
                            'width': width,
                            'height': height,
                            'confidence': float(score),
                            'keypoints': kps,
                            'width_height_ratio': width / height if height > 0 else 0,
                            'class': int(classes[i]) if len(classes) > i else 0
                        }
                        
                        detections.append(detection)
                        
                except Exception as e:
                    logger.error(f"Error processing detection result: {e}")
                    continue
        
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
        valid_head_points = [p for p in head_points if len(p) >= 2 and (len(p) < 3 or p[2] > 0.3)]
        
        if valid_head_points:
            head_ys = [p[1] for p in valid_head_points]
            head_xs = [p[0] for p in valid_head_points]
            features['head_center_y'] = sum(head_ys) / len(head_ys)
            features['head_center_x'] = sum(head_xs) / len(head_xs)
            features['head_min_y'] = min(head_ys)
            features['head_max_y'] = max(head_ys)
            features['head_valid_points'] = len(valid_head_points)
        else:
            bbox = detection['bbox']
            features['head_center_y'] = bbox[1] + detection['height'] * 0.2
            features['head_center_x'] = (bbox[0] + bbox[2]) / 2
            features['head_min_y'] = bbox[1]
            features['head_max_y'] = bbox[1] + detection['height'] * 0.3
            features['head_valid_points'] = 0
        
        shoulder_points = [left_shoulder, right_shoulder]
        valid_shoulder_points = [p for p in shoulder_points if len(p) >= 2 and (len(p) < 3 or p[2] > 0.3)]
        
        if valid_shoulder_points:
            shoulder_ys = [p[1] for p in valid_shoulder_points]
            shoulder_xs = [p[0] for p in valid_shoulder_points]
            features['shoulder_center_y'] = sum(shoulder_ys) / len(shoulder_ys)
            features['shoulder_center_x'] = sum(shoulder_xs) / len(shoulder_xs)
            features['shoulder_width'] = max(shoulder_xs) - min(shoulder_xs) if len(shoulder_xs) >= 2 else 0
        else:
            bbox = detection['bbox']
            features['shoulder_center_y'] = bbox[1] + detection['height'] * 0.3
            features['shoulder_center_x'] = (bbox[0] + bbox[2]) / 2
            features['shoulder_width'] = 0
        
        hip_points = [left_hip, right_hip]
        valid_hip_points = [p for p in hip_points if len(p) >= 2 and (len(p) < 3 or p[2] > 0.3)]
        
        if valid_hip_points:
            hip_ys = [p[1] for p in valid_hip_points]
            hip_xs = [p[0] for p in valid_hip_points]
            features['hip_center_y'] = sum(hip_ys) / len(hip_ys)
            features['hip_center_x'] = sum(hip_xs) / len(hip_xs)
            features['hip_width'] = max(hip_xs) - min(hip_xs) if len(hip_xs) >= 2 else 0
        else:
            bbox = detection['bbox']
            features['hip_center_y'] = bbox[1] + detection['height'] * 0.6
            features['hip_center_x'] = (bbox[0] + bbox[2]) / 2
            features['hip_width'] = 0
        
        torso_vertical = features['hip_center_y'] - features['shoulder_center_y']
        torso_horizontal = features['hip_center_x'] - features['shoulder_center_x']
        
        if torso_vertical > 0:
            features['torso_angle'] = np.degrees(np.arctan2(abs(torso_horizontal), torso_vertical))
            features['torso_direction'] = 'left' if torso_horizontal > 0 else 'right'
        else:
            features['torso_angle'] = 90.0
            features['torso_direction'] = 'unknown'
        
        ankle_points = [left_ankle, right_ankle]
        valid_ankle_points = [p for p in ankle_points if len(p) >= 2 and (len(p) < 3 or p[2] > 0.3)]
        
        if valid_ankle_points:
            ankle_ys = [p[1] for p in valid_ankle_points]
            ankle_xs = [p[0] for p in valid_ankle_points]
            features['ankle_center_y'] = sum(ankle_ys) / len(ankle_ys)
            features['ankle_center_x'] = sum(ankle_xs) / len(ankle_xs)
        else:
            bbox = detection['bbox']
            features['ankle_center_y'] = bbox[1] + detection['height']
            features['ankle_center_x'] = (bbox[0] + bbox[2]) / 2
        
        frame_height = detection['height'] if detection['height'] > 0 else 480
        features['head_relative_height'] = features['head_center_y'] / frame_height
        
        if features['ankle_center_y'] > features['head_center_y']:
            features['head_ankle_distance'] = features['head_center_y'] / features['ankle_center_y']
        else:
            features['head_ankle_distance'] = 0.3
        
        knee_points = [left_knee, right_knee]
        valid_knee_points = [p for p in knee_points if len(p) >= 2 and (len(p) < 3 or p[2] > 0.3)]
        
        if valid_knee_points:
            knee_ys = [p[1] for p in valid_knee_points]
            features['knee_center_y'] = sum(knee_ys) / len(knee_ys)
            
            if features['knee_center_y'] > features['hip_center_y'] and features['ankle_center_y'] > features['knee_center_y']:
                thigh_length = features['knee_center_y'] - features['hip_center_y']
                calf_length = features['ankle_center_y'] - features['knee_center_y']
                features['leg_ratio'] = thigh_length / calf_length if calf_length > 0 else 1.0
                
                full_leg_length = features['ankle_center_y'] - features['hip_center_y']
                torso_length = features['hip_center_y'] - features['shoulder_center_y']
                
                if full_leg_length > 0:
                    features['leg_torso_ratio'] = torso_length / full_leg_length
                else:
                    features['leg_torso_ratio'] = 1.0
            else:
                features['leg_ratio'] = 1.0
                features['leg_torso_ratio'] = 1.0
        else:
            features['leg_ratio'] = 1.0
            features['leg_torso_ratio'] = 1.0
        
        if valid_shoulder_points and valid_hip_points:
            shoulder_y = features['shoulder_center_y']
            hip_y = features['hip_center_y']
            bbox_height = detection['height']
            
            upper_body_ratio = (hip_y - shoulder_y) / bbox_height if bbox_height > 0 else 0.5
            features['upper_body_ratio'] = upper_body_ratio
            
            if features['width_height_ratio'] > 1.2 and upper_body_ratio < 0.3:
                features['pose_orientation'] = 'lying'
            elif features['torso_angle'] > 60:
                features['pose_orientation'] = 'leaning'
            else:
                features['pose_orientation'] = 'standing'
        else:
            features['upper_body_ratio'] = 0.5
            features['pose_orientation'] = 'unknown'
        
        return features
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict[str, Any]], 
                         fall_detections: List[bool] = None,
                         draw_keypoints: bool = True,
                         draw_skeleton: bool = True) -> np.ndarray:
        if fall_detections is None:
            fall_detections = [False] * len(detections)
        
        SKELETON_CONNECTIONS = [
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)
        ]
        
        for i, detection in enumerate(detections):
            x1, y1, x2, y2 = detection['bbox']
            is_fall = fall_detections[i] if i < len(fall_detections) else False
            
            color = (0, 0, 255) if is_fall else (0, 255, 0)
            label = "FALL" if is_fall else "Standing"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if draw_keypoints and 'keypoints' in detection:
                keypoints = detection['keypoints']
                
                if draw_skeleton and len(keypoints) >= 17:
                    for connection in SKELETON_CONNECTIONS:
                        p1_idx, p2_idx = connection
                        if p1_idx < len(keypoints) and p2_idx < len(keypoints):
                            p1 = keypoints[p1_idx]
                            p2 = keypoints[p2_idx]
                            
                            if len(p1) >= 3 and len(p2) >= 3:
                                if p1[2] > 0.3 and p2[2] > 0.3:
                                    pt1 = (int(p1[0]), int(p1[1]))
                                    pt2 = (int(p2[0]), int(p2[1]))
                                    cv2.line(frame, pt1, pt2, color, 2)
                
                for kp in keypoints:
                    if len(kp) >= 3 and kp[2] > 0.3:
                        x, y = int(kp[0]), int(kp[1])
                        cv2.circle(frame, (x, y), 4, color, -1)
                        cv2.circle(frame, (x, y), 2, (255, 255, 255), -1)
        
        return frame
    
    def update_thresholds(self, confidence: float = None, iou: float = None):
        if confidence is not None:
            self.confidence_threshold = max(0.1, min(0.95, confidence))
            config._config.setdefault('detection', {})['confidence_threshold'] = self.confidence_threshold
        
        if iou is not None:
            self.iou_threshold = max(0.1, min(0.95, iou))
            config._config.setdefault('detection', {})['iou_threshold'] = self.iou_threshold
        
        logger.info(f"Updated thresholds: confidence={self.confidence_threshold}, iou={self.iou_threshold}")
