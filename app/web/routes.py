import cv2
import threading
import time
from datetime import datetime, timedelta
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from flask_cors import CORS
import os
import sys

from app.core.video_stream import VideoStream, MultiCameraManager
from app.core.yolo_detector import YOLODetector
from app.core.fall_detector import FallDetector
from app.core.alarm_manager import alarm_manager
from app.core.notification import notification_manager
from app.core.database import database
from app.core.zone_manager import zone_manager
from app.utils.config import config


class DetectionEngine:
    def __init__(self):
        self.video_stream: VideoStream = None
        self.multi_camera_manager = MultiCameraManager()
        self.yolo_detector = YOLODetector()
        self.fall_detector = FallDetector()
        
        self._running: bool = False
        self._thread: threading.Thread = None
        self._lock: threading.Lock = threading.Lock()
        
        self._latest_frame = None
        self._latest_annotated_frame = None
        
        self._current_detections = []
        self._current_fall_detections = []
        
        self._stats = {
            'fps': 0.0,
            'frame_count': 0,
            'detection_count': 0,
            'fall_count': 0,
            'last_fall_time': None
        }
        
        self._alarm_status = {
            'active': False,
            'cooldown_remaining': 0.0,
            'last_alarm_time': None,
            'last_alarm_data': None
        }
    
    def init_camera(self, camera_id: int = 0, source_type: str = "camera", name: str = "Camera"):
        if self.video_stream and self.video_stream.is_opened:
            self.video_stream.release()
        
        self.video_stream = VideoStream(
            source_id=camera_id,
            source_type=source_type,
            name=name
        )
        return self.video_stream.open()
    
    def start(self):
        if self._running:
            return
        
        if self.video_stream and not self.video_stream.is_opened:
            self.video_stream.open()
        
        self._running = True
        self._thread = threading.Thread(target=self._detection_loop, daemon=True)
        self._thread.start()
    
    def stop(self):
        self._running = False
        
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        
        if self.video_stream:
            self.video_stream.release()
    
    def _detection_loop(self):
        frame_count = 0
        start_time = time.time()
        
        while self._running:
            if not self.video_stream or not self.video_stream.is_opened:
                time.sleep(0.1)
                continue
            
            ret, frame = self.video_stream.read()
            if not ret:
                time.sleep(0.01)
                continue
            
            with self._lock:
                self._latest_frame = frame.copy()
            
            alarm_manager.add_frame_to_buffer(frame, camera_id=self.video_stream.source_id)
            
            detections = self.yolo_detector.detect(frame)
            
            filtered_detections = zone_manager.filter_detections(
                detections, 
                camera_id=self.video_stream.source_id
            )
            
            features_list = []
            for detection in filtered_detections:
                features = self.yolo_detector.extract_pose_features(detection)
                features_list.append(features)
            
            fall_detections = self.fall_detector.detect_fall(features_list)
            
            annotated_frame = frame.copy()
            annotated_frame = self.yolo_detector.draw_detections(
                annotated_frame, 
                filtered_detections, 
                fall_detections
            )
            
            annotated_frame = zone_manager.draw_zones(
                annotated_frame, 
                camera_id=self.video_stream.source_id
            )
            
            with self._lock:
                self._latest_annotated_frame = annotated_frame.copy()
                self._current_detections = filtered_detections
                self._current_fall_detections = fall_detections
            
            if any(fall_detections) and not self._alarm_status['active']:
                fall_index = fall_detections.index(True)
                detection_details = features_list[fall_index] if fall_index < len(features_list) else {}
                
                alarm_result = alarm_manager.trigger_alarm(
                    frame=frame,
                    camera_id=self.video_stream.source_id,
                    camera_name=self.video_stream.name,
                    confidence=filtered_detections[fall_index].get('confidence', 0.0),
                    detection_details=detection_details
                )
                
                if alarm_result.get('success', False):
                    self._stats['fall_count'] += 1
                    self._stats['last_fall_time'] = datetime.now().isoformat()
                    
                    self._alarm_status['active'] = True
                    self._alarm_status['last_alarm_time'] = datetime.now().isoformat()
                    self._alarm_status['last_alarm_data'] = alarm_result.get('alarm_data', {})
                    
                    event_id = database.save_fall_event(
                        camera_id=self.video_stream.source_id,
                        camera_name=self.video_stream.name,
                        confidence=filtered_detections[fall_index].get('confidence', 0.0),
                        screenshot_path=alarm_result['alarm_data'].get('screenshot_path', ''),
                        detection_details=str(detection_details)
                    )
                    
                    notification_result = notification_manager.send_all_notifications(
                        alarm_result['alarm_data']
                    )
                    
                    if notification_result.get('any_success', False):
                        database.update_event_notification(
                            event_id=event_id,
                            notification_sent=True,
                            notification_type=notification_result.get('notification_type', '')
                        )
            
            if self._alarm_status['active']:
                self._alarm_status['cooldown_remaining'] = alarm_manager.get_cooldown_remaining()
                if self._alarm_status['cooldown_remaining'] <= 0:
                    self._alarm_status['active'] = False
            
            frame_count += 1
            self._stats['frame_count'] += 1
            self._stats['detection_count'] += len(filtered_detections)
            
            elapsed = time.time() - start_time
            if elapsed > 1.0:
                self._stats['fps'] = frame_count / elapsed
                frame_count = 0
                start_time = time.time()
    
    def get_latest_frame(self):
        with self._lock:
            return self._latest_annotated_frame if self._latest_annotated_frame is not None else self._latest_frame
    
    def get_status(self):
        return {
            'running': self._running,
            'camera_opened': self.video_stream.is_opened if self.video_stream else False,
            'camera_name': self.video_stream.name if self.video_stream else '',
            'camera_id': self.video_stream.source_id if self.video_stream else 0,
            'stats': self._stats.copy(),
            'alarm': self._alarm_status.copy(),
            'detection_count': len(self._current_detections),
            'fall_detected': any(self._current_fall_detections)
        }
    
    def get_detections(self):
        with self._lock:
            return {
                'detections': self._current_detections.copy(),
                'fall_detections': self._current_fall_detections.copy()
            }


detection_engine = DetectionEngine()


def create_app():
    app = Flask(__name__, 
                template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
                static_folder=os.path.join(os.path.dirname(__file__), 'static'))
    
    app.secret_key = config.get('web.secret_key', 'fall-detection-secret-key')
    CORS(app)
    
    @app.route('/')
    def index():
        return render_template('index.html')
    
    @app.route('/api/status')
    def api_status():
        status = detection_engine.get_status()
        return jsonify(status)
    
    @app.route('/api/start', methods=['POST'])
    def api_start():
        camera_id = request.json.get('camera_id', 0) if request.is_json else 0
        camera_name = request.json.get('camera_name', 'Camera') if request.is_json else 'Camera'
        
        if not detection_engine.video_stream or detection_engine.video_stream.source_id != camera_id:
            detection_engine.init_camera(camera_id=camera_id, name=camera_name)
        
        detection_engine.start()
        return jsonify({'success': True, 'message': 'Detection started'})
    
    @app.route('/api/stop', methods=['POST'])
    def api_stop():
        detection_engine.stop()
        return jsonify({'success': True, 'message': 'Detection stopped'})
    
    @app.route('/api/detections')
    def api_detections():
        detections = detection_engine.get_detections()
        return jsonify(detections)
    
    @app.route('/api/events')
    def api_events():
        page = request.args.get('page', 1, type=int)
        limit = request.args.get('limit', 20, type=int)
        camera_id = request.args.get('camera_id', None, type=int)
        start_date = request.args.get('start_date', None)
        end_date = request.args.get('end_date', None)
        
        offset = (page - 1) * limit
        
        events = database.get_fall_events(
            limit=limit,
            offset=offset,
            camera_id=camera_id,
            start_time=start_date,
            end_time=end_date
        )
        
        total = database.get_fall_events_count(
            camera_id=camera_id,
            start_time=start_date,
            end_time=end_date
        )
        
        return jsonify({
            'events': events,
            'total': total,
            'page': page,
            'limit': limit,
            'pages': (total + limit - 1) // limit
        })
    
    @app.route('/api/events/<int:event_id>')
    def api_event_detail(event_id):
        event = database.get_fall_event(event_id)
        if event:
            return jsonify(event)
        return jsonify({'error': 'Event not found'}), 404
    
    @app.route('/api/events/<int:event_id>', methods=['DELETE'])
    def api_delete_event(event_id):
        success = database.delete_fall_event(event_id)
        if success:
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to delete event'}), 404
    
    @app.route('/api/zones')
    def api_get_zones():
        return jsonify(zone_manager.to_dict())
    
    @app.route('/api/zones', methods=['POST'])
    def api_set_zones():
        if request.is_json:
            zone_manager.from_dict(request.json)
            return jsonify({'success': True})
        return jsonify({'error': 'Invalid JSON'}), 400
    
    @app.route('/api/settings')
    def api_get_settings():
        return jsonify({
            'fall_detection': {
                'width_height_ratio_threshold': config.get('fall_detection.width_height_ratio_threshold'),
                'head_height_drop_threshold': config.get('fall_detection.head_height_drop_threshold'),
                'torso_angle_threshold': config.get('fall_detection.torso_angle_threshold'),
                'consecutive_frames': config.get('fall_detection.consecutive_frames'),
                'cooldown_seconds': config.get('fall_detection.cooldown_seconds')
            },
            'notification': {
                'email_enabled': notification_manager.is_email_enabled(),
                'sms_enabled': notification_manager.is_sms_enabled()
            },
            'detection': {
                'confidence_threshold': config.get('detection.confidence_threshold')
            }
        })
    
    @app.route('/api/test-notification', methods=['POST'])
    def api_test_notification():
        test_data = {
            'timestamp': datetime.now().isoformat(),
            'camera_name': '测试摄像头',
            'confidence': 0.95
        }
        
        result = notification_manager.send_all_notifications(test_data)
        return jsonify(result)
    
    def generate_frames():
        while True:
            frame = detection_engine.get_latest_frame()
            if frame is None:
                time.sleep(0.1)
                continue
            
            try:
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ret:
                    continue
                
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except Exception as e:
                time.sleep(0.1)
                continue
    
    @app.route('/video_feed')
    def video_feed():
        return Response(generate_frames(),
                       mimetype='multipart/x-mixed-replace; boundary=frame')
    
    @app.route('/screenshots/<path:filename>')
    def serve_screenshot(filename):
        screenshots_path = config.get('storage.screenshots.path', 'data/screenshots')
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        full_path = os.path.join(base_dir, screenshots_path) if not os.path.isabs(screenshots_path) else screenshots_path
        return send_from_directory(full_path, filename)
    
    @app.route('/videos/<path:filename>')
    def serve_video(filename):
        videos_path = config.get('storage.videos.path', 'data/videos')
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        full_path = os.path.join(base_dir, videos_path) if not os.path.isabs(videos_path) else videos_path
        return send_from_directory(full_path, filename)
    
    return app
