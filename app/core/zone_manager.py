import json
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2


class DetectionZone:
    def __init__(self, zone_id: int, name: str, points: List[Tuple[int, int]], 
                 zone_type: str = "detection"):
        self.zone_id = zone_id
        self.name = name
        self.points = points
        self.zone_type = zone_type
        self.enabled = True
        self._polygon = np.array(points, np.int32).reshape((-1, 1, 2)) if points else None
    
    def is_point_in_zone(self, x: int, y: int) -> bool:
        if not self.enabled or self._polygon is None:
            return False
        
        result = cv2.pointPolygonTest(self._polygon, (float(x), float(y)), False)
        return result >= 0
    
    def is_bbox_in_zone(self, bbox: Tuple[int, int, int, int]) -> bool:
        if not self.enabled or self._polygon is None:
            return False
        
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        return self.is_point_in_zone(center_x, center_y)
    
    def get_bbox_overlap_ratio(self, bbox: Tuple[int, int, int, int]) -> float:
        if not self.enabled or self._polygon is None:
            return 0.0
        
        x1, y1, x2, y2 = bbox
        bbox_area = (x2 - x1) * (y2 - y1)
        
        if bbox_area <= 0:
            return 0.0
        
        points_to_check = [
            ((x1 + x2) // 2, (y1 + y2) // 2),
            (x1, y1), (x2, y1), (x1, y2), (x2, y2)
        ]
        
        points_in_zone = sum(1 for p in points_to_check if self.is_point_in_zone(p[0], p[1]))
        
        return points_in_zone / len(points_to_check)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'zone_id': self.zone_id,
            'name': self.name,
            'points': self.points,
            'zone_type': self.zone_type,
            'enabled': self.enabled
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DetectionZone':
        zone = cls(
            zone_id=data.get('zone_id', 0),
            name=data.get('name', ''),
            points=data.get('points', []),
            zone_type=data.get('zone_type', 'detection')
        )
        zone.enabled = data.get('enabled', True)
        return zone


class ZoneManager:
    def __init__(self):
        self._detection_zones: Dict[int, DetectionZone] = {}
        self._privacy_zones: Dict[int, DetectionZone] = {}
        self._camera_zones: Dict[int, Dict[str, List[int]]] = {}
        self._enabled: bool = True
    
    def add_detection_zone(self, zone: DetectionZone, camera_id: Optional[int] = None):
        self._detection_zones[zone.zone_id] = zone
        
        if camera_id is not None:
            if camera_id not in self._camera_zones:
                self._camera_zones[camera_id] = {'detection': [], 'privacy': []}
            if zone.zone_id not in self._camera_zones[camera_id]['detection']:
                self._camera_zones[camera_id]['detection'].append(zone.zone_id)
    
    def add_privacy_zone(self, zone: DetectionZone, camera_id: Optional[int] = None):
        self._privacy_zones[zone.zone_id] = zone
        
        if camera_id is not None:
            if camera_id not in self._camera_zones:
                self._camera_zones[camera_id] = {'detection': [], 'privacy': []}
            if zone.zone_id not in self._camera_zones[camera_id]['privacy']:
                self._camera_zones[camera_id]['privacy'].append(zone.zone_id)
    
    def remove_zone(self, zone_id: int):
        if zone_id in self._detection_zones:
            del self._detection_zones[zone_id]
        if zone_id in self._privacy_zones:
            del self._privacy_zones[zone_id]
        
        for camera_id in self._camera_zones:
            if zone_id in self._camera_zones[camera_id]['detection']:
                self._camera_zones[camera_id]['detection'].remove(zone_id)
            if zone_id in self._camera_zones[camera_id]['privacy']:
                self._camera_zones[camera_id]['privacy'].remove(zone_id)
    
    def get_detection_zones_for_camera(self, camera_id: int) -> List[DetectionZone]:
        zones = []
        
        if camera_id in self._camera_zones:
            zone_ids = self._camera_zones[camera_id]['detection']
            zones = [self._detection_zones[zid] for zid in zone_ids if zid in self._detection_zones]
        
        if not zones:
            zones = list(self._detection_zones.values())
        
        return [z for z in zones if z.enabled]
    
    def get_privacy_zones_for_camera(self, camera_id: int) -> List[DetectionZone]:
        zones = []
        
        if camera_id in self._camera_zones:
            zone_ids = self._camera_zones[camera_id]['privacy']
            zones = [self._privacy_zones[zid] for zid in zone_ids if zid in self._privacy_zones]
        
        if not zones:
            zones = list(self._privacy_zones.values())
        
        return [z for z in zones if z.enabled]
    
    def should_detect_bbox(self, bbox: Tuple[int, int, int, int], camera_id: int = 0) -> bool:
        if not self._enabled:
            return True
        
        detection_zones = self.get_detection_zones_for_camera(camera_id)
        
        if not detection_zones:
            return True
        
        for zone in detection_zones:
            if zone.is_bbox_in_zone(bbox):
                return True
        
        return False
    
    def is_in_privacy_zone(self, bbox: Tuple[int, int, int, int], camera_id: int = 0) -> bool:
        privacy_zones = self.get_privacy_zones_for_camera(camera_id)
        
        for zone in privacy_zones:
            if zone.get_bbox_overlap_ratio(bbox) > 0.3:
                return True
        
        return False
    
    def apply_privacy_mask(self, frame, camera_id: int = 0):
        privacy_zones = self.get_privacy_zones_for_camera(camera_id)
        
        for zone in privacy_zones:
            if zone._polygon is not None:
                cv2.fillPoly(frame, [zone._polygon], (0, 0, 0))
        
        return frame
    
    def draw_zones(self, frame, camera_id: int = 0):
        detection_zones = self.get_detection_zones_for_camera(camera_id)
        privacy_zones = self.get_privacy_zones_for_camera(camera_id)
        
        for zone in detection_zones:
            if zone._polygon is not None:
                cv2.polylines(frame, [zone._polygon], True, (0, 255, 0), 2)
                if zone.points:
                    first_point = zone.points[0]
                    cv2.putText(frame, zone.name, (first_point[0], first_point[1] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        for zone in privacy_zones:
            if zone._polygon is not None:
                cv2.polylines(frame, [zone._polygon], True, (0, 0, 255), 2)
                if zone.points:
                    first_point = zone.points[0]
                    cv2.putText(frame, zone.name, (first_point[0], first_point[1] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        return frame
    
    def filter_detections(self, detections: List[Dict], camera_id: int = 0) -> List[Dict]:
        if not self._enabled:
            return detections
        
        filtered = []
        
        for detection in detections:
            bbox = detection.get('bbox', (0, 0, 0, 0))
            
            if self.is_in_privacy_zone(bbox, camera_id):
                continue
            
            if not self.should_detect_bbox(bbox, camera_id):
                continue
            
            filtered.append(detection)
        
        return filtered
    
    def set_enabled(self, enabled: bool):
        self._enabled = enabled
    
    def is_enabled(self) -> bool:
        return self._enabled
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'enabled': self._enabled,
            'detection_zones': [z.to_dict() for z in self._detection_zones.values()],
            'privacy_zones': [z.to_dict() for z in self._privacy_zones.values()],
            'camera_zones': self._camera_zones
        }
    
    def from_dict(self, data: Dict[str, Any]):
        self._enabled = data.get('enabled', True)
        
        for zone_data in data.get('detection_zones', []):
            zone = DetectionZone.from_dict(zone_data)
            self._detection_zones[zone.zone_id] = zone
        
        for zone_data in data.get('privacy_zones', []):
            zone = DetectionZone.from_dict(zone_data)
            self._privacy_zones[zone.zone_id] = zone
        
        self._camera_zones = data.get('camera_zones', {})
    
    def save_to_file(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    def load_from_file(self, filepath: str):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.from_dict(data)
        except (FileNotFoundError, json.JSONDecodeError):
            pass


zone_manager = ZoneManager()
