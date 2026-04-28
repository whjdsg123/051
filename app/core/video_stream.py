import cv2
import threading
import time
from typing import Optional, Tuple, Dict, Any
from queue import Queue
from app.utils.config import config


class VideoStream:
    def __init__(self, source_id: int = 0, source_type: str = "camera", name: str = "Camera"):
        self.source_id = source_id
        self.source_type = source_type
        self.name = name
        
        self.video_width = config.get('video.resize_width', 640)
        self.video_height = config.get('video.resize_height', 480)
        self.fps = config.get('video.fps', 30)
        
        self.cap: Optional[cv2.VideoCapture] = None
        self._stopped: bool = False
        self._thread: Optional[threading.Thread] = None
        self._frame_queue: Queue = Queue(maxsize=1)
        self._lock: threading.Lock = threading.Lock()
        
        self._fps_actual: float = 0.0
        self._frame_count: int = 0
        self._start_time: float = 0
        
        self.is_opened: bool = False
    
    def open(self) -> bool:
        try:
            if self.source_type == "camera":
                self.cap = cv2.VideoCapture(self.source_id, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(self.source_id)
            
            if not self.cap.isOpened():
                return False
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.video_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.video_height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            self.is_opened = True
            self._stopped = False
            self._start_time = time.time()
            self._frame_count = 0
            
            self._thread = threading.Thread(target=self._update, daemon=True)
            self._thread.start()
            
            return True
            
        except Exception as e:
            print(f"Failed to open video source {self.source_id}: {e}")
            return False
    
    def _update(self):
        while not self._stopped:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    if frame.shape[1] != self.video_width or frame.shape[0] != self.video_height:
                        frame = cv2.resize(frame, (self.video_width, self.video_height))
                    
                    with self._lock:
                        if not self._frame_queue.empty():
                            try:
                                self._frame_queue.get_nowait()
                            except:
                                pass
                        self._frame_queue.put(frame)
                    
                    self._frame_count += 1
                    elapsed = time.time() - self._start_time
                    if elapsed > 0:
                        self._fps_actual = self._frame_count / elapsed
                else:
                    time.sleep(0.01)
            else:
                time.sleep(0.01)
    
    def read(self) -> Tuple[bool, Optional[Any]]:
        if not self.is_opened or self._stopped:
            return False, None
        
        with self._lock:
            if not self._frame_queue.empty():
                return True, self._frame_queue.get()
        
        return False, None
    
    def get_fps(self) -> float:
        return self._fps_actual
    
    def get_resolution(self) -> Tuple[int, int]:
        return (self.video_width, self.video_height)
    
    def release(self):
        self._stopped = True
        
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        
        if self.cap:
            self.cap.release()
        
        self.is_opened = False


class MultiCameraManager:
    def __init__(self):
        self.cameras: Dict[int, VideoStream] = {}
        self.current_camera_id: int = 0
        self._polling_enabled: bool = config.get('multi_camera.enabled', False)
        self._polling_interval: int = config.get('multi_camera.polling_interval', 10)
        self._last_poll_time: float = time.time()
    
    def add_camera(self, camera_id: int, camera: VideoStream):
        self.cameras[camera_id] = camera
    
    def remove_camera(self, camera_id: int):
        if camera_id in self.cameras:
            self.cameras[camera_id].release()
            del self.cameras[camera_id]
    
    def start_all(self):
        for camera_id, camera in self.cameras.items():
            if not camera.is_opened:
                camera.open()
    
    def stop_all(self):
        for camera_id, camera in self.cameras.items():
            camera.release()
    
    def read_current(self) -> Tuple[bool, Optional[Any], int]:
        if self._polling_enabled:
            self._check_polling()
        
        if self.current_camera_id in self.cameras:
            camera = self.cameras[self.current_camera_id]
            ret, frame = camera.read()
            return ret, frame, self.current_camera_id
        
        return False, None, -1
    
    def _check_polling(self):
        current_time = time.time()
        if current_time - self._last_poll_time >= self._polling_interval:
            self._last_poll_time = current_time
            self._switch_to_next_camera()
    
    def _switch_to_next_camera(self):
        if not self.cameras:
            return
        
        camera_ids = list(self.cameras.keys())
        try:
            current_index = camera_ids.index(self.current_camera_id)
            next_index = (current_index + 1) % len(camera_ids)
            self.current_camera_id = camera_ids[next_index]
        except ValueError:
            if camera_ids:
                self.current_camera_id = camera_ids[0]
    
    def set_current_camera(self, camera_id: int):
        if camera_id in self.cameras:
            self.current_camera_id = camera_id
    
    def get_camera_info(self) -> Dict[int, Dict[str, Any]]:
        info = {}
        for camera_id, camera in self.cameras.items():
            info[camera_id] = {
                'name': camera.name,
                'is_opened': camera.is_opened,
                'fps': camera.get_fps(),
                'resolution': camera.get_resolution(),
                'is_current': camera_id == self.current_camera_id
            }
        return info
