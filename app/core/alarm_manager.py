import os
import cv2
import time
import threading
from datetime import datetime
from typing import Optional, Dict, Any, List
from collections import deque
from queue import Queue
from app.utils.config import config


class FrameBuffer:
    def __init__(self, max_seconds: float = 5.0, fps: float = 15.0):
        self.max_frames = int(max_seconds * fps)
        self.buffer: deque = deque(maxlen=self.max_frames)
        self.fps = fps
    
    def add_frame(self, frame):
        self.buffer.append(frame.copy())
    
    def get_frames(self) -> List:
        return list(self.buffer)
    
    def clear(self):
        self.buffer.clear()


class ScreenshotManager:
    def __init__(self):
        screenshots_path = config.get('storage.screenshots.path', 'data/screenshots')
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.screenshots_dir = os.path.join(base_dir, screenshots_path) if not os.path.isabs(screenshots_path) else screenshots_path
        
        if not os.path.exists(self.screenshots_dir):
            os.makedirs(self.screenshots_dir, exist_ok=True)
        
        self.format = config.get('storage.screenshots.format', 'jpg')
        self.quality = config.get('storage.screenshots.quality', 95)
    
    def save_screenshot(self, frame, camera_id: int = 0, suffix: str = "") -> str:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"fall_cam{camera_id}_{timestamp}"
        
        if suffix:
            filename += f"_{suffix}"
        
        filename += f".{self.format}"
        
        filepath = os.path.join(self.screenshots_dir, filename)
        
        if self.format.lower() in ['jpg', 'jpeg']:
            cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        else:
            cv2.imwrite(filepath, frame)
        
        return filepath


class VideoClipManager:
    def __init__(self):
        videos_path = config.get('storage.videos.path', 'data/videos')
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.videos_dir = os.path.join(base_dir, videos_path) if not os.path.isabs(videos_path) else videos_path
        
        if not os.path.exists(self.videos_dir):
            os.makedirs(self.videos_dir, exist_ok=True)
        
        self.format = config.get('storage.videos.format', 'mp4')
        self.before_seconds = config.get('storage.videos.before_seconds', 3)
        self.after_seconds = config.get('storage.videos.after_seconds', 2)
        self.fps = config.get('storage.videos.fps', 15)
        
        self._recording_post_fall: bool = False
        self._post_fall_frames: int = 0
        self._max_post_fall_frames: int = int(self.after_seconds * self.fps)
    
    def save_video_clip(self, 
                        pre_fall_frames: List,
                        post_fall_frames: List,
                        camera_id: int = 0,
                        width: int = 640,
                        height: int = 480) -> str:
        if not pre_fall_frames and not post_fall_frames:
            return ""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"fall_clip_cam{camera_id}_{timestamp}.{self.format}"
        filepath = os.path.join(self.videos_dir, filename)
        
        all_frames = pre_fall_frames + post_fall_frames
        
        if self.format.lower() == 'mp4':
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        else:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
        
        writer = cv2.VideoWriter(filepath, fourcc, self.fps, (width, height))
        
        for frame in all_frames:
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
        
        writer.release()
        
        return filepath


class AlarmManager:
    def __init__(self):
        self.screenshot_manager = ScreenshotManager()
        self.video_clip_manager = VideoClipManager()
        
        self._alarm_active: bool = False
        self._last_alarm_time: float = 0
        self._cooldown_seconds = config.get('fall_detection.cooldown_seconds', 30)
        
        self._frame_buffers: Dict[int, FrameBuffer] = {}
        self._pre_fall_frames: Dict[int, List] = {}
        
        self._alarm_callbacks: List = []
        
        self._notification_queue: Queue = Queue()
        self._notification_thread: Optional[threading.Thread] = None
        self._stop_notification: bool = False
    
    def init_camera_buffer(self, camera_id: int):
        if camera_id not in self._frame_buffers:
            self._frame_buffers[camera_id] = FrameBuffer(
                max_seconds=self.video_clip_manager.before_seconds,
                fps=self.video_clip_manager.fps
            )
    
    def add_frame_to_buffer(self, frame, camera_id: int = 0):
        self.init_camera_buffer(camera_id)
        self._frame_buffers[camera_id].add_frame(frame)
    
    def trigger_alarm(self, frame, camera_id: int = 0, camera_name: str = "", 
                       confidence: float = 0.0, detection_details: Dict = None) -> Dict[str, Any]:
        if self._alarm_active:
            elapsed = time.time() - self._last_alarm_time
            if elapsed < self._cooldown_seconds:
                return {
                    'success': False,
                    'reason': 'In cooldown period',
                    'cooldown_remaining': self._cooldown_seconds - elapsed
                }
        
        self._alarm_active = True
        self._last_alarm_time = time.time()
        
        alarm_data = {
            'timestamp': datetime.now().isoformat(),
            'camera_id': camera_id,
            'camera_name': camera_name,
            'confidence': confidence,
            'detection_details': detection_details or {},
            'screenshot_path': "",
            'video_path': ""
        }
        
        screenshot_path = self.screenshot_manager.save_screenshot(
            frame, 
            camera_id,
            suffix="alarm"
        )
        alarm_data['screenshot_path'] = screenshot_path
        
        if camera_id in self._frame_buffers:
            self._pre_fall_frames[camera_id] = self._frame_buffers[camera_id].get_frames().copy()
        
        for callback in self._alarm_callbacks:
            try:
                callback(alarm_data)
            except Exception as e:
                print(f"Alarm callback error: {e}")
        
        return {
            'success': True,
            'alarm_data': alarm_data
        }
    
    def complete_video_recording(self, post_fall_frames: List, 
                                   camera_id: int = 0,
                                   width: int = 640,
                                   height: int = 480) -> str:
        pre_frames = self._pre_fall_frames.get(camera_id, [])
        
        video_path = self.video_clip_manager.save_video_clip(
            pre_fall_frames=pre_frames,
            post_fall_frames=post_fall_frames,
            camera_id=camera_id,
            width=width,
            height=height
        )
        
        return video_path
    
    def is_alarm_active(self) -> bool:
        if not self._alarm_active:
            return False
        
        elapsed = time.time() - self._last_alarm_time
        if elapsed >= self._cooldown_seconds:
            self._alarm_active = False
            return False
        
        return True
    
    def get_cooldown_remaining(self) -> float:
        if not self._alarm_active:
            return 0.0
        
        elapsed = time.time() - self._last_alarm_time
        remaining = max(0.0, self._cooldown_seconds - elapsed)
        return remaining
    
    def reset(self):
        self._alarm_active = False
        self._last_alarm_time = 0
        self._frame_buffers.clear()
        self._pre_fall_frames.clear()
    
    def register_alarm_callback(self, callback):
        if callback not in self._alarm_callbacks:
            self._alarm_callbacks.append(callback)
    
    def unregister_alarm_callback(self, callback):
        if callback in self._alarm_callbacks:
            self._alarm_callbacks.remove(callback)


alarm_manager = AlarmManager()
