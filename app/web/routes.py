import cv2
import threading
import time
import os
import sys
import json
import logging
from datetime import datetime, timedelta
from collections import deque
from typing import List, Optional, Dict, Any
from pathlib import Path

from flask import Flask, render_template, Response, jsonify, request, send_from_directory, redirect, url_for, session, g
from flask_cors import CORS

from app.core.video_stream import VideoStream, MultiCameraManager
from app.core.yolo_detector import YOLODetector, model_manager
from app.core.fall_detector import FallDetector
from app.core.alarm_manager import alarm_manager, ScreenshotManager, VideoClipManager
from app.core.notification import notification_manager
from app.core.database import database
from app.core.zone_manager import zone_manager
from app.core.auth import user_manager, login_required, admin_required, get_current_user
from app.utils.config import config


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoRecorder:
    def __init__(self):
        self.pre_buffer_seconds = config.get('storage.videos.before_seconds', 3)
        self.post_buffer_seconds = config.get('storage.videos.after_seconds', 2)
        self.fps = config.get('storage.videos.fps', 15)
        self.max_pre_frames = int(self.pre_buffer_seconds * 30)
        
        self._pre_frames: Dict[int, deque] = {}
        self._recording_post_frames: Dict[int, List] = {}
        self._is_recording: Dict[int, bool] = {}
        self._lock = threading.Lock()
        
        videos_path = config.get('storage.videos.path', 'data/videos')
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.videos_dir = os.path.join(base_dir, videos_path) if not os.path.isabs(videos_path) else videos_path
        os.makedirs(self.videos_dir, exist_ok=True)
        
        logger.info(f"VideoRecorder initialized: pre={self.pre_buffer_seconds}s, post={self.post_buffer_seconds}s")
    
    def add_frame(self, frame, camera_id: int = 0):
        with self._lock:
            if camera_id not in self._pre_frames:
                self._pre_frames[camera_id] = deque(maxlen=self.max_pre_frames)
            
            self._pre_frames[camera_id].append(frame.copy())
            
            if self._is_recording.get(camera_id, False):
                if camera_id in self._recording_post_frames:
                    max_post_frames = int(self.post_buffer_seconds * 30)
                    if len(self._recording_post_frames[camera_id]) < max_post_frames:
                        self._recording_post_frames[camera_id].append(frame.copy())
    
    def start_recording(self, camera_id: int = 0) -> bool:
        with self._lock:
            self._is_recording[camera_id] = True
            self._recording_post_frames[camera_id] = []
            logger.info(f"Started recording for camera {camera_id}")
            return True
    
    def stop_and_save(self, camera_id: int = 0, 
                      width: int = 640, height: int = 480) -> Optional[str]:
        with self._lock:
            if camera_id not in self._is_recording:
                return None
            
            self._is_recording[camera_id] = False
            
            pre_frames = list(self._pre_frames.get(camera_id, deque()))
            post_frames = self._recording_post_frames.get(camera_id, [])
            
            if not pre_frames and not post_frames:
                logger.warning("No frames to save")
                return None
            
            all_frames = pre_frames + post_frames
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"fall_{camera_id}_{timestamp}.mp4"
            filepath = os.path.join(self.videos_dir, filename)
            
            try:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(filepath, fourcc, self.fps, (width, height))
                
                for frame in all_frames:
                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(frame, (width, height))
                    writer.write(frame)
                
                writer.release()
                logger.info(f"Video saved: {filepath} ({len(all_frames)} frames)")
                
                return filepath
                
            except Exception as e:
                logger.error(f"Failed to save video: {e}")
                return None
            finally:
                if camera_id in self._recording_post_frames:
                    self._recording_post_frames[camera_id] = []
    
    def is_recording(self, camera_id: int = 0) -> bool:
        return self._is_recording.get(camera_id, False)


video_recorder = VideoRecorder()


class DetectionEngine:
    def __init__(self):
        self.video_stream: Optional[VideoStream] = None
        self.multi_camera_manager = MultiCameraManager()
        self.yolo_detector = YOLODetector()
        self.fall_detector = FallDetector()
        
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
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
            'last_alarm_data': None,
            'current_event_id': None
        }
        
        self._screenshot_manager = ScreenshotManager()
    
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
        
        self.fall_detector.reset()
        
        self._running = True
        self._thread = threading.Thread(target=self._detection_loop, daemon=True)
        self._thread.start()
        logger.info("Detection engine started")
    
    def stop(self):
        self._running = False
        
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        
        if self.video_stream:
            self.video_stream.release()
        
        logger.info("Detection engine stopped")
    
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
            
            current_camera_id = self.video_stream.source_id
            
            video_recorder.add_frame(frame, camera_id=current_camera_id)
            
            with self._lock:
                self._latest_frame = frame.copy()
            
            alarm_manager.add_frame_to_buffer(frame, camera_id=current_camera_id)
            
            detections = self.yolo_detector.detect(frame)
            
            filtered_detections = zone_manager.filter_detections(
                detections, 
                camera_id=current_camera_id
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
                fall_detections,
                draw_keypoints=True,
                draw_skeleton=True
            )
            
            annotated_frame = zone_manager.draw_zones(
                annotated_frame, 
                camera_id=current_camera_id
            )
            
            with self._lock:
                self._latest_annotated_frame = annotated_frame.copy()
                self._current_detections = filtered_detections
                self._current_fall_detections = fall_detections
            
            if any(fall_detections) and not self._alarm_status['active']:
                fall_index = fall_detections.index(True)
                detection_details = features_list[fall_index] if fall_index < len(features_list) else {}
                
                screenshot_path = self._screenshot_manager.save_screenshot(
                    frame, 
                    camera_id=current_camera_id,
                    suffix="alarm"
                )
                
                video_recorder.start_recording(camera_id=current_camera_id)
                
                alarm_data = {
                    'timestamp': datetime.now().isoformat(),
                    'camera_id': current_camera_id,
                    'camera_name': self.video_stream.name,
                    'confidence': filtered_detections[fall_index].get('confidence', 0.0),
                    'screenshot_path': screenshot_path,
                    'detection_details': detection_details
                }
                
                self._stats['fall_count'] += 1
                self._stats['last_fall_time'] = datetime.now().isoformat()
                
                self._alarm_status['active'] = True
                self._alarm_status['last_alarm_time'] = datetime.now().isoformat()
                self._alarm_status['last_alarm_data'] = alarm_data
                
                event_id = database.save_fall_event(
                    camera_id=current_camera_id,
                    camera_name=self.video_stream.name,
                    confidence=filtered_detections[fall_index].get('confidence', 0.0),
                    screenshot_path=screenshot_path,
                    detection_details=str(detection_details)
                )
                self._alarm_status['current_event_id'] = event_id
                
                notification_result = notification_manager.send_all_notifications(
                    alarm_data,
                    async_mode=True
                )
                
                if notification_result.get('any_success', False) or notification_result.get('queued', False):
                    database.update_event_notification(
                        event_id=event_id,
                        notification_sent=True,
                        notification_type=notification_result.get('notification_type', 'queued')
                    )
                
                logger.warning(f"FALL DETECTED! Event ID: {event_id}, Camera: {self.video_stream.name}")
            
            if self._alarm_status['active']:
                self._alarm_status['cooldown_remaining'] = alarm_manager.get_cooldown_remaining()
                
                if video_recorder.is_recording(current_camera_id):
                    cooldown_elapsed = config.get('fall_detection.cooldown_seconds', 30) - self._alarm_status['cooldown_remaining']
                    if cooldown_elapsed >= config.get('storage.videos.after_seconds', 2):
                        video_path = video_recorder.stop_and_save(
                            camera_id=current_camera_id,
                            width=self.video_stream.video_width if self.video_stream else 640,
                            height=self.video_stream.video_height if self.video_stream else 480
                        )
                        
                        if video_path and self._alarm_status['current_event_id']:
                            with database._get_connection() as conn:
                                cursor = conn.cursor()
                                cursor.execute('''
                                    UPDATE fall_events SET video_path = ? WHERE id = ?
                                ''', (video_path, self._alarm_status['current_event_id']))
                                conn.commit()
                
                if self._alarm_status['cooldown_remaining'] <= 0:
                    self._alarm_status['active'] = False
                    self._alarm_status['current_event_id'] = None
            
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
            'fall_detected': any(self._current_fall_detections),
            'model_info': self.yolo_detector.get_model_info()
        }
    
    def get_detections(self):
        with self._lock:
            return {
                'detections': self._current_detections.copy(),
                'fall_detections': self._current_fall_detections.copy()
            }


detection_engine = DetectionEngine()
notification_manager.start_async()


def create_app():
    app = Flask(__name__, 
                template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
                static_folder=os.path.join(os.path.dirname(__file__), 'static'))
    
    app.secret_key = config.get('web.secret_key', 'fall-detection-secret-key')
    app.permanent_session_lifetime = timedelta(hours=config.get('auth.session_duration_hours', 24))
    
    CORS(app)
    
    auth_enabled = config.get('auth.enabled', True)
    
    @app.before_request
    def before_request():
        g.auth_enabled = auth_enabled
        
        if auth_enabled:
            g.current_user = get_current_user()
        else:
            g.current_user = {'id': 1, 'username': 'guest', 'role': 'admin'}
    
    @app.context_processor
    def inject_user():
        return {
            'current_user': g.get('current_user'),
            'auth_enabled': g.get('auth_enabled', True)
        }
    
    @app.route('/login')
    def login_page():
        if not auth_enabled:
            return redirect(url_for('index'))
        
        if g.get('current_user'):
            return redirect(url_for('index'))
        
        return render_template('login.html')
    
    @app.route('/logout')
    def logout():
        session_token = session.pop('session_token', None)
        if session_token:
            user_manager.invalidate_session(session_token)
        
        return redirect(url_for('login_page'))
    
    @app.route('/api/auth/login', methods=['POST'])
    def api_login():
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Invalid request format'}), 400
        
        username = request.json.get('username', '').strip()
        password = request.json.get('password', '')
        remember = request.json.get('remember', False)
        
        if not username or not password:
            return jsonify({'success': False, 'error': '请输入用户名和密码'})
        
        user = user_manager.authenticate_user(username, password)
        
        if not user:
            return jsonify({'success': False, 'error': '用户名或密码错误'})
        
        duration_hours = 24 * 7 if remember else config.get('auth.session_duration_hours', 24)
        
        session_token = user_manager.create_session(
            user_id=user['id'],
            duration_hours=duration_hours,
            ip_address=request.remote_addr,
            user_agent=request.user_agent.string if request.user_agent else ''
        )
        
        if not session_token:
            return jsonify({'success': False, 'error': '创建会话失败'})
        
        session['session_token'] = session_token
        if remember:
            session.permanent = True
        
        logger.info(f"User logged in: {username} (IP: {request.remote_addr})")
        
        return jsonify({
            'success': True,
            'user': {
                'id': user['id'],
                'username': user['username'],
                'email': user.get('email', ''),
                'role': user.get('role', 'user')
            },
            'redirect': '/'
        })
    
    @app.route('/api/auth/logout', methods=['POST'])
    def api_logout():
        session_token = session.pop('session_token', None)
        if session_token:
            user_manager.invalidate_session(session_token)
        
        return jsonify({'success': True})
    
    @app.route('/api/auth/change-password', methods=['POST'])
    @login_required
    def api_change_password():
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Invalid request'}), 400
        
        old_password = request.json.get('old_password', '')
        new_password = request.json.get('new_password', '')
        
        if not old_password or not new_password:
            return jsonify({'success': False, 'error': '请输入旧密码和新密码'})
        
        if len(new_password) < 6:
            return jsonify({'success': False, 'error': '新密码长度至少6位'})
        
        user = g.current_user
        success = user_manager.change_password(user['user_id'], old_password, new_password)
        
        if success:
            logger.info(f"Password changed for user: {user['username']}")
            return jsonify({'success': True, 'message': '密码修改成功'})
        else:
            return jsonify({'success': False, 'error': '旧密码错误'})
    
    @app.route('/api/auth/current-user')
    def api_current_user():
        user = g.get('current_user')
        if user:
            return jsonify({
                'success': True,
                'user': {
                    'id': user.get('user_id'),
                    'username': user.get('username'),
                    'email': user.get('email', ''),
                    'role': user.get('role', 'user')
                }
            })
        return jsonify({'success': False, 'error': 'Not logged in'}), 401
    
    @app.route('/')
    def index():
        if auth_enabled and not g.get('current_user'):
            return redirect(url_for('login_page', redirect=request.path))
        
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
        logger.info(f"Detection started on camera {camera_id}")
        return jsonify({'success': True, 'message': 'Detection started'})
    
    @app.route('/api/stop', methods=['POST'])
    def api_stop():
        detection_engine.stop()
        logger.info("Detection stopped")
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
            logger.info(f"Event deleted: {event_id}")
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to delete event'}), 404
    
    @app.route('/api/zones')
    def api_get_zones():
        return jsonify(zone_manager.to_dict())
    
    @app.route('/api/zones', methods=['POST'])
    def api_set_zones():
        if request.is_json:
            zone_manager.from_dict(request.json)
            logger.info("Zone configuration updated")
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
                'email': notification_manager.email_notifier.get_config(),
                'sms': notification_manager.sms_notifier.get_config()
            },
            'detection': {
                'confidence_threshold': config.get('detection.confidence_threshold'),
                'iou_threshold': config.get('detection.iou_threshold'),
                'device': config.get('detection.device'),
                'model': config.get('detection.model')
            },
            'auth': {
                'enabled': auth_enabled
            }
        })
    
    @app.route('/api/settings', methods=['POST'])
    def api_save_settings():
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Invalid JSON'}), 400
        
        settings = request.json
        saved = []
        
        if 'fall_detection' in settings:
            fd = settings['fall_detection']
            for key, value in fd.items():
                config.set(f'fall_detection.{key}', value)
                saved.append(f'fall_detection.{key}')
            
            if 'width_height_ratio_threshold' in fd:
                detection_engine.fall_detector.width_height_ratio_threshold = fd['width_height_ratio_threshold']
            if 'head_height_drop_threshold' in fd:
                detection_engine.fall_detector.head_height_drop_threshold = fd['head_height_drop_threshold']
            if 'torso_angle_threshold' in fd:
                detection_engine.fall_detector.torso_angle_threshold = fd['torso_angle_threshold']
            if 'consecutive_frames' in fd:
                detection_engine.fall_detector.consecutive_frames = fd['consecutive_frames']
            if 'cooldown_seconds' in fd:
                detection_engine.fall_detector.cooldown_seconds = fd['cooldown_seconds']
        
        if 'detection' in settings:
            dt = settings['detection']
            if 'confidence_threshold' in dt:
                detection_engine.yolo_detector.update_thresholds(confidence=dt['confidence_threshold'])
            if 'iou_threshold' in dt:
                detection_engine.yolo_detector.update_thresholds(iou=dt['iou_threshold'])
        
        if 'notification' in settings:
            notif = settings['notification']
            if 'email' in notif:
                notification_manager.update_email_config(notif['email'])
            if 'sms' in notif:
                notification_manager.update_sms_config(notif['sms'])
        
        logger.info(f"Settings saved: {saved}")
        
        return jsonify({
            'success': True,
            'message': f'保存了 {len(saved)} 项设置'
        })
    
    @app.route('/api/settings/save-file', methods=['POST'])
    @admin_required
    def api_save_settings_to_file():
        success = config.save_to_file()
        if success:
            logger.info("Settings saved to file")
            return jsonify({'success': True, 'message': '设置已保存到配置文件'})
        return jsonify({'success': False, 'error': '保存失败'})
    
    @app.route('/api/models')
    def api_list_models():
        available = model_manager.list_available_models()
        downloaded = model_manager.list_downloaded_models()
        
        result = []
        for model_name, info in available.items():
            model_info = info.copy()
            model_info['name'] = model_name
            model_info['downloaded'] = model_name in downloaded
            result.append(model_info)
        
        return jsonify({
            'models': result,
            'current_model': config.get('detection.model')
        })
    
    @app.route('/api/models/download/<model_name>', methods=['POST'])
    @admin_required
    def api_download_model(model_name):
        try:
            model_path = model_manager.get_model_path(model_name)
            return jsonify({
                'success': True,
                'message': f'Model {model_name} downloaded',
                'path': str(model_path)
            })
        except Exception as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500
    
    @app.route('/api/models/switch/<model_name>', methods=['POST'])
    @admin_required
    def api_switch_model(model_name):
        try:
            model_path = model_manager.get_model_path(model_name)
            
            config.set('detection.model', model_name)
            
            was_running = detection_engine._running
            if was_running:
                detection_engine.stop()
            
            detection_engine.yolo_detector = YOLODetector()
            
            if was_running:
                detection_engine.start()
            
            logger.info(f"Model switched to: {model_name}")
            
            return jsonify({
                'success': True,
                'message': f'已切换到模型: {model_name}',
                'model_info': detection_engine.yolo_detector.get_model_info()
            })
            
        except Exception as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500
    
    @app.route('/api/cameras')
    def api_list_cameras():
        cameras = []
        configs = database.get_all_camera_configs()
        
        cameras.append({
            'id': 0,
            'name': '默认摄像头',
            'source_type': 'camera',
            'enabled': True,
            'is_current': detection_engine.video_stream is not None and detection_engine.video_stream.source_id == 0
        })
        
        for cfg in configs:
            cameras.append({
                'id': cfg['camera_id'],
                'name': cfg.get('camera_name', f'摄像头 {cfg["camera_id"]}'),
                'source_type': cfg.get('source_type', 'camera'),
                'enabled': cfg.get('enabled', 1) == 1,
                'detection_zone': cfg.get('detection_zone', ''),
                'privacy_zone': cfg.get('privacy_zone', ''),
                'is_current': detection_engine.video_stream is not None and detection_engine.video_stream.source_id == cfg['camera_id']
            })
        
        return jsonify({'cameras': cameras})
    
    @app.route('/api/cameras', methods=['POST'])
    @admin_required
    def api_add_camera():
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Invalid JSON'}), 400
        
        camera_id = request.json.get('camera_id')
        camera_name = request.json.get('name', f'摄像头 {camera_id}')
        source_type = request.json.get('source_type', 'camera')
        enabled = request.json.get('enabled', True)
        
        if camera_id is None:
            return jsonify({'success': False, 'error': 'Camera ID required'}), 400
        
        database.save_camera_config(
            camera_id=camera_id,
            camera_name=camera_name,
            source_type=source_type,
            enabled=enabled
        )
        
        logger.info(f"Camera added/updated: {camera_id} - {camera_name}")
        
        return jsonify({'success': True, 'message': '摄像头配置已保存'})
    
    @app.route('/api/cameras/<int:camera_id>', methods=['DELETE'])
    @admin_required
    def api_delete_camera(camera_id):
        if camera_id == 0:
            return jsonify({'success': False, 'error': '无法删除默认摄像头'}), 400
        
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM camera_config WHERE camera_id = ?', (camera_id,))
            conn.commit()
            
            if cursor.rowcount > 0:
                logger.info(f"Camera deleted: {camera_id}")
                return jsonify({'success': True})
        
        return jsonify({'success': False, 'error': '摄像头不存在'})
    
    @app.route('/api/test-notification', methods=['POST'])
    def api_test_notification():
        test_data = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'camera_name': '测试摄像头',
            'camera_id': 0,
            'confidence': 0.95
        }
        
        result = notification_manager.send_all_notifications(test_data, async_mode=False)
        return jsonify(result)
    
    @app.route('/api/test-email', methods=['POST'])
    def api_test_email():
        result = notification_manager.test_email()
        return jsonify(result)
    
    @app.route('/api/test-sms', methods=['POST'])
    def api_test_sms():
        result = notification_manager.test_sms()
        return jsonify(result)
    
    @app.route('/api/users')
    @admin_required
    def api_list_users():
        users = user_manager.list_users()
        return jsonify({'users': users})
    
    @app.route('/api/users', methods=['POST'])
    @admin_required
    def api_create_user():
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Invalid JSON'}), 400
        
        username = request.json.get('username', '').strip()
        password = request.json.get('password', '')
        email = request.json.get('email', '')
        role = request.json.get('role', 'user')
        
        if not username or not password:
            return jsonify({'success': False, 'error': '用户名和密码必填'}), 400
        
        if len(password) < 6:
            return jsonify({'success': False, 'error': '密码至少6位'}), 400
        
        user_id = user_manager.create_user(username, password, email, role)
        
        if user_id:
            logger.info(f"User created: {username} (Role: {role})")
            return jsonify({'success': True, 'user_id': user_id})
        else:
            return jsonify({'success': False, 'error': '用户名已存在'}), 400
    
    @app.route('/api/users/<int:user_id>', methods=['PUT'])
    @admin_required
    def api_update_user(user_id):
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Invalid JSON'}), 400
        
        updates = {}
        if 'email' in request.json:
            updates['email'] = request.json['email']
        if 'role' in request.json:
            updates['role'] = request.json['role']
        if 'is_active' in request.json:
            updates['is_active'] = request.json['is_active']
        
        if not updates:
            return jsonify({'success': False, 'error': '没有要更新的字段'}), 400
        
        success = user_manager.update_user(user_id, **updates)
        
        if success:
            logger.info(f"User updated: {user_id}")
            return jsonify({'success': True})
        else:
            return jsonify({'success': False, 'error': '用户不存在'}), 404
    
    @app.route('/api/users/<int:user_id>', methods=['DELETE'])
    @admin_required
    def api_delete_user(user_id):
        success = user_manager.delete_user(user_id)
        
        if success:
            logger.info(f"User deleted: {user_id}")
            return jsonify({'success': True})
        else:
            return jsonify({'success': False, 'error': '无法删除该用户'}), 400
    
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
