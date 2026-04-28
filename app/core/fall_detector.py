import time
from typing import List, Dict, Any, Optional
from collections import deque
from app.utils.config import config


class FallDetector:
    def __init__(self):
        self.width_height_ratio_threshold = config.get('fall_detection.width_height_ratio_threshold', 1.5)
        self.head_height_drop_threshold = config.get('fall_detection.head_height_drop_threshold', 0.3)
        self.torso_angle_threshold = config.get('fall_detection.torso_angle_threshold', 45)
        self.consecutive_frames = config.get('fall_detection.consecutive_frames', 10)
        self.cooldown_seconds = config.get('fall_detection.cooldown_seconds', 30)
        
        self._person_history: Dict[int, Dict[str, Any]] = {}
        self._last_fall_time: float = 0
        self._in_cooldown: bool = False
        self._fall_detected: bool = False
        self._current_fall_person: Optional[int] = None
    
    def detect_fall(self, features_list: List[Dict[str, Any]]) -> List[bool]:
        if self._in_cooldown:
            current_time = time.time()
            if current_time - self._last_fall_time >= self.cooldown_seconds:
                self._in_cooldown = False
                self._fall_detected = False
                self._current_fall_person = None
            else:
                return [False] * len(features_list)
        
        results = [False] * len(features_list)
        
        current_person_ids = set()
        
        for i, features in enumerate(features_list):
            person_id = self._identify_person(features, i)
            current_person_ids.add(person_id)
            
            if person_id not in self._person_history:
                self._person_history[person_id] = {
                    'head_heights': deque(maxlen=self.consecutive_frames * 2),
                    'width_ratios': deque(maxlen=self.consecutive_frames * 2),
                    'torso_angles': deque(maxlen=self.consecutive_frames * 2),
                    'consecutive_fall_frames': 0,
                    'last_update': time.time()
                }
            
            history = self._person_history[person_id]
            
            head_ratio = features.get('head_relative_height', 0.5)
            width_ratio = features.get('width_height_ratio', 0.5)
            torso_angle = features.get('torso_angle', 0)
            
            history['head_heights'].append(head_ratio)
            history['width_ratios'].append(width_ratio)
            history['torso_angles'].append(torso_angle)
            history['last_update'] = time.time()
            
            is_fall, fall_score = self._analyze_fall(features, history)
            
            if is_fall:
                history['consecutive_fall_frames'] += 1
                
                if history['consecutive_fall_frames'] >= self.consecutive_frames:
                    if not self._fall_detected:
                        self._fall_detected = True
                        self._current_fall_person = person_id
                        self._last_fall_time = time.time()
                        self._in_cooldown = True
                    
                    results[i] = True
            else:
                history['consecutive_fall_frames'] = max(0, history['consecutive_fall_frames'] - 1)
        
        self._cleanup_old_persons(current_person_ids)
        
        return results
    
    def _identify_person(self, features: Dict[str, Any], index: int) -> int:
        bbox = features.get('bbox', (0, 0, 100, 100))
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        
        best_match_id = None
        best_distance = float('inf')
        
        for person_id, history in self._person_history.items():
            if 'last_bbox' in history:
                last_center = (
                    (history['last_bbox'][0] + history['last_bbox'][2]) / 2,
                    (history['last_bbox'][1] + history['last_bbox'][3]) / 2
                )
                distance = ((center_x - last_center[0]) ** 2 + (center_y - last_center[1]) ** 2) ** 0.5
                
                if distance < 100 and distance < best_distance:
                    best_distance = distance
                    best_match_id = person_id
        
        if best_match_id is not None:
            self._person_history[best_match_id]['last_bbox'] = bbox
            return best_match_id
        else:
            new_id = int(time.time() * 1000) % 100000 + index
            self._person_history[new_id] = {
                'head_heights': deque(maxlen=self.consecutive_frames * 2),
                'width_ratios': deque(maxlen=self.consecutive_frames * 2),
                'torso_angles': deque(maxlen=self.consecutive_frames * 2),
                'consecutive_fall_frames': 0,
                'last_update': time.time(),
                'last_bbox': bbox
            }
            return new_id
    
    def _analyze_fall(self, features: Dict[str, Any], history: Dict[str, Any]) -> tuple:
        width_ratio = features.get('width_height_ratio', 0.5)
        torso_angle = features.get('torso_angle', 0)
        head_ankle_distance = features.get('head_ankle_distance', 0.5)
        
        head_heights = history['head_heights']
        width_ratios = history['width_ratios']
        torso_angles = history['torso_angles']
        
        fall_score = 0.0
        criteria_met = []
        
        if width_ratio > self.width_height_ratio_threshold:
            fall_score += 0.3
            criteria_met.append('width_ratio')
        
        if torso_angle > self.torso_angle_threshold:
            fall_score += 0.3
            criteria_met.append('torso_angle')
        
        if len(head_heights) >= self.consecutive_frames:
            recent_heads = list(head_heights)[-self.consecutive_frames:]
            older_heads = list(head_heights)[:-self.consecutive_frames] if len(head_heights) > self.consecutive_frames else []
            
            if older_heads:
                avg_old_head = sum(older_heads[-5:]) / min(len(older_heads), 5)
                avg_recent_head = sum(recent_heads[-5:]) / min(len(recent_heads), 5)
                
                head_drop = avg_recent_head - avg_old_head
                
                if head_drop > self.head_height_drop_threshold:
                    fall_score += 0.4
                    criteria_met.append('head_drop')
        
        if head_ankle_distance < 0.4:
            fall_score += 0.2
            criteria_met.append('head_ankle')
        
        if len(width_ratios) >= 3:
            recent_widths = list(width_ratios)[-3:]
            avg_recent_width = sum(recent_widths) / len(recent_widths)
            
            if avg_recent_width > self.width_height_ratio_threshold * 0.9:
                fall_score += 0.1
                criteria_met.append('consistent_width')
        
        is_fall = fall_score >= 0.5 and len(criteria_met) >= 2
        
        return is_fall, fall_score
    
    def _cleanup_old_persons(self, current_ids: set):
        current_time = time.time()
        persons_to_remove = []
        
        for person_id, history in self._person_history.items():
            if person_id not in current_ids:
                if current_time - history['last_update'] > 5.0:
                    persons_to_remove.append(person_id)
        
        for person_id in persons_to_remove:
            if person_id != self._current_fall_person:
                del self._person_history[person_id]
    
    def is_fall_active(self) -> bool:
        return self._fall_detected and self._in_cooldown
    
    def get_cooldown_remaining(self) -> float:
        if not self._in_cooldown:
            return 0.0
        elapsed = time.time() - self._last_fall_time
        remaining = max(0.0, self.cooldown_seconds - elapsed)
        return remaining
    
    def reset(self):
        self._person_history.clear()
        self._last_fall_time = 0
        self._in_cooldown = False
        self._fall_detected = False
        self._current_fall_person = None
