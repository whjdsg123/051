import yaml
import os
import json
import threading
from typing import Any, Dict, Optional, List
from datetime import datetime
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConfigManager:
    _instance = None
    _config: Dict[str, Any] = {}
    _lock: threading.Lock = threading.Lock()
    _config_path: str = ""
    _database_initialized: bool = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def initialize(self, config_path: Optional[str] = None):
        with self._lock:
            if config_path is None:
                base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
                config_path = os.path.join(base_dir, 'config.yaml')
            
            self._config_path = config_path
            self._load_config(config_path)
            self._init_database_settings()
    
    def _load_config(self, config_path: str):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                loaded_config = yaml.safe_load(f)
                if loaded_config and isinstance(loaded_config, dict):
                    self._deep_update(self._config, loaded_config)
                logger.info(f"Configuration loaded from: {config_path}")
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_path}, using defaults")
            self._config = self._get_default_config()
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            self._config = self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        return {
            'system': {
                'name': 'Fall Detection System',
                'version': '1.0.0',
                'debug': True
            },
            'video': {
                'sources': [
                    {'type': 'camera', 'id': 0, 'name': 'Front Camera', 'enabled': True}
                ],
                'frame_interval': 1,
                'resize_width': 640,
                'resize_height': 480,
                'fps': 30
            },
            'detection': {
                'model': 'yolov8n-pose.pt',
                'confidence_threshold': 0.5,
                'iou_threshold': 0.5,
                'device': 'cpu'
            },
            'fall_detection': {
                'width_height_ratio_threshold': 1.5,
                'head_height_drop_threshold': 0.3,
                'torso_angle_threshold': 45,
                'consecutive_frames': 10,
                'cooldown_seconds': 30
            },
            'database': {
                'type': 'sqlite',
                'path': 'data/database/fall_events.db'
            },
            'notification': {
                'email': {
                    'enabled': True,
                    'smtp_server': 'smtp.gmail.com',
                    'smtp_port': 587,
                    'sender_email': '',
                    'sender_password': '',
                    'receiver_email': '',
                    'use_tls': True
                },
                'aliyun_sms': {
                    'enabled': False,
                    'access_key_id': '',
                    'access_key_secret': '',
                    'sign_name': '',
                    'template_code': '',
                    'phone_number': '',
                    'endpoint': 'dysmsapi.aliyuncs.com'
                }
            },
            'storage': {
                'screenshots': {
                    'path': 'data/screenshots',
                    'format': 'jpg',
                    'quality': 95
                },
                'videos': {
                    'path': 'data/videos',
                    'format': 'mp4',
                    'before_seconds': 3,
                    'after_seconds': 2,
                    'fps': 15
                }
            },
            'web': {
                'host': '0.0.0.0',
                'port': 5000,
                'secret_key': 'fall-detection-secret-key-2024',
                'debug': True
            },
            'auth': {
                'enabled': True,
                'session_duration_hours': 24
            }
        }
    
    def _deep_update(self, target: Dict, source: Dict):
        for key, value in source.items():
            if isinstance(value, dict) and key in target and isinstance(target[key], dict):
                self._deep_update(target[key], value)
            else:
                target[key] = value
    
    def _init_database_settings(self):
        try:
            from app.core.database import database
            
            with database._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS system_settings (
                        key TEXT PRIMARY KEY,
                        value TEXT,
                        value_type TEXT DEFAULT 'string',
                        description TEXT,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                
                conn.commit()
            
            self._database_initialized = True
            self._sync_settings_from_db()
            
        except Exception as e:
            logger.warning(f"Database settings not available: {e}")
    
    def _sync_settings_from_db(self):
        if not self._database_initialized:
            return
        
        try:
            from app.core.database import database
            
            with database._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT key, value, value_type FROM system_settings')
                rows = cursor.fetchall()
                
                for row in rows:
                    key = row['key']
                    value_str = row['value']
                    value_type = row['value_type']
                    
                    try:
                        if value_type == 'int':
                            value = int(value_str)
                        elif value_type == 'float':
                            value = float(value_str)
                        elif value_type == 'bool':
                            value = value_str.lower() in ('true', '1', 'yes')
                        elif value_type == 'json':
                            value = json.loads(value_str)
                        else:
                            value = value_str
                        
                        self.set(key, value, save_to_db=False)
                        
                    except Exception as e:
                        logger.warning(f"Failed to parse setting {key}: {e}")
        
        except Exception as e:
            logger.error(f"Error syncing settings from DB: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any, save_to_db: bool = True, 
            description: str = "") -> bool:
        keys = key.split('.')
        config_ref = self._config
        
        for k in keys[:-1]:
            if k not in config_ref:
                config_ref[k] = {}
            if not isinstance(config_ref[k], dict):
                config_ref[k] = {}
            config_ref = config_ref[k]
        
        last_key = keys[-1]
        config_ref[last_key] = value
        
        logger.info(f"Setting updated: {key} = {value}")
        
        if save_to_db and self._database_initialized:
            try:
                self._save_setting_to_db(key, value, description)
            except Exception as e:
                logger.error(f"Failed to save setting to DB: {e}")
        
        return True
    
    def _save_setting_to_db(self, key: str, value: Any, description: str = ""):
        from app.core.database import database
        
        if isinstance(value, bool):
            value_str = str(value)
            value_type = 'bool'
        elif isinstance(value, int):
            value_str = str(value)
            value_type = 'int'
        elif isinstance(value, float):
            value_str = str(value)
            value_type = 'float'
        elif isinstance(value, (dict, list)):
            value_str = json.dumps(value, ensure_ascii=False)
            value_type = 'json'
        else:
            value_str = str(value)
            value_type = 'string'
        
        with database._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO system_settings 
                (key, value, value_type, description, updated_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (key, value_str, value_type, description, datetime.now().isoformat()))
            
            conn.commit()
    
    def get_all_settings(self) -> Dict[str, Any]:
        return self._config.copy()
    
    def get_settings_by_prefix(self, prefix: str) -> Dict[str, Any]:
        result = {}
        prefix_parts = prefix.split('.')
        
        for full_key in self._flatten_dict(self._config):
            key_parts = full_key.split('.')
            if len(key_parts) >= len(prefix_parts):
                if key_parts[:len(prefix_parts)] == prefix_parts:
                    result[full_key] = self.get(full_key)
        
        return result
    
    def _flatten_dict(self, d: Dict, parent_key: str = '') -> Dict[str, Any]:
        items = {}
        for k, v in d.items():
            new_key = f"{parent_key}.{k}" if parent_key else k
            if isinstance(v, dict):
                items.update(self._flatten_dict(v, new_key))
            else:
                items[new_key] = v
        return items
    
    def save_to_file(self, filepath: Optional[str] = None) -> bool:
        if filepath is None:
            filepath = self._config_path
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                yaml.dump(
                    self._config, 
                    f, 
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False
                )
            
            logger.info(f"Configuration saved to: {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save config file: {e}")
            return False
    
    def reload(self) -> bool:
        if self._config_path and os.path.exists(self._config_path):
            try:
                with self._lock:
                    with open(self._config_path, 'r', encoding='utf-8') as f:
                        loaded_config = yaml.safe_load(f)
                        if loaded_config and isinstance(loaded_config, dict):
                            self._config = loaded_config
                
                logger.info("Configuration reloaded")
                return True
                
            except Exception as e:
                logger.error(f"Failed to reload config: {e}")
                return False
        return False
    
    def reset_to_defaults(self) -> bool:
        try:
            with self._lock:
                self._config = self._get_default_config()
                logger.info("Configuration reset to defaults")
                return True
        except Exception as e:
            logger.error(f"Failed to reset config: {e}")
            return False
    
    @property
    def config(self) -> Dict[str, Any]:
        return self._config


config = ConfigManager()
config.initialize()
