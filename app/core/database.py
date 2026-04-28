import os
import sqlite3
from datetime import datetime
from typing import List, Dict, Any, Optional
from contextlib import contextmanager
from app.utils.config import config


class DatabaseManager:
    def __init__(self):
        db_path = config.get('database.path', 'data/database/fall_events.db')
        
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.db_path = os.path.join(base_dir, db_path) if not os.path.isabs(db_path) else db_path
        
        db_dir = os.path.dirname(self.db_path)
        if not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
        
        self._init_database()
    
    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def _init_database(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS fall_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_time TIMESTAMP NOT NULL,
                    camera_id INTEGER NOT NULL,
                    camera_name TEXT,
                    confidence REAL NOT NULL,
                    screenshot_path TEXT,
                    video_path TEXT,
                    detection_details TEXT,
                    notification_sent INTEGER DEFAULT 0,
                    notification_type TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_event_time ON fall_events(event_time)
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_camera_id ON fall_events(camera_id)
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS camera_config (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id INTEGER UNIQUE NOT NULL,
                    camera_name TEXT,
                    source_type TEXT DEFAULT 'camera',
                    enabled INTEGER DEFAULT 1,
                    detection_zone TEXT,
                    privacy_zone TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS system_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
    
    def save_fall_event(self, 
                         camera_id: int,
                         camera_name: str = "",
                         confidence: float = 0.0,
                         screenshot_path: str = "",
                         video_path: str = "",
                         detection_details: str = "",
                         notification_sent: bool = False,
                         notification_type: str = "") -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            event_time = datetime.now().isoformat()
            
            cursor.execute('''
                INSERT INTO fall_events 
                (event_time, camera_id, camera_name, confidence, 
                 screenshot_path, video_path, detection_details, 
                 notification_sent, notification_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                event_time,
                camera_id,
                camera_name,
                confidence,
                screenshot_path,
                video_path,
                detection_details,
                1 if notification_sent else 0,
                notification_type
            ))
            
            conn.commit()
            return cursor.lastrowid
    
    def get_fall_event(self, event_id: int) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM fall_events WHERE id = ?', (event_id,))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_dict(row)
            return None
    
    def get_fall_events(self, 
                        limit: int = 100,
                        offset: int = 0,
                        camera_id: Optional[int] = None,
                        start_time: Optional[str] = None,
                        end_time: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = 'SELECT * FROM fall_events WHERE 1=1'
            params = []
            
            if camera_id is not None:
                query += ' AND camera_id = ?'
                params.append(camera_id)
            
            if start_time:
                query += ' AND event_time >= ?'
                params.append(start_time)
            
            if end_time:
                query += ' AND event_time <= ?'
                params.append(end_time)
            
            query += ' ORDER BY event_time DESC LIMIT ? OFFSET ?'
            params.extend([limit, offset])
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            return [self._row_to_dict(row) for row in rows]
    
    def get_fall_events_count(self,
                               camera_id: Optional[int] = None,
                               start_time: Optional[str] = None,
                               end_time: Optional[str] = None) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = 'SELECT COUNT(*) FROM fall_events WHERE 1=1'
            params = []
            
            if camera_id is not None:
                query += ' AND camera_id = ?'
                params.append(camera_id)
            
            if start_time:
                query += ' AND event_time >= ?'
                params.append(start_time)
            
            if end_time:
                query += ' AND event_time <= ?'
                params.append(end_time)
            
            cursor.execute(query, params)
            return cursor.fetchone()[0]
    
    def update_event_notification(self, event_id: int, 
                                   notification_sent: bool, 
                                   notification_type: str = "") -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE fall_events 
                SET notification_sent = ?, notification_type = ?
                WHERE id = ?
            ''', (1 if notification_sent else 0, notification_type, event_id))
            
            conn.commit()
            return cursor.rowcount > 0
    
    def delete_fall_event(self, event_id: int) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM fall_events WHERE id = ?', (event_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    def save_camera_config(self,
                            camera_id: int,
                            camera_name: str = "",
                            source_type: str = "camera",
                            enabled: bool = True,
                            detection_zone: str = "",
                            privacy_zone: str = "") -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO camera_config 
                (camera_id, camera_name, source_type, enabled, detection_zone, privacy_zone)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                camera_id,
                camera_name,
                source_type,
                1 if enabled else 0,
                detection_zone,
                privacy_zone
            ))
            
            conn.commit()
            return True
    
    def get_camera_config(self, camera_id: int) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM camera_config WHERE camera_id = ?', (camera_id,))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_dict(row)
            return None
    
    def get_all_camera_configs(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM camera_config ORDER BY camera_id')
            rows = cursor.fetchall()
            
            return [self._row_to_dict(row) for row in rows]
    
    def _row_to_dict(self, row) -> Dict[str, Any]:
        if row is None:
            return {}
        return dict(row)


database = DatabaseManager()
