import os
import json
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from functools import wraps
from flask import request, session, redirect, url_for, jsonify, g
import logging

from app.core.database import database
from app.utils.config import config


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def hash_password(password: str, salt: str = None) -> tuple:
    if salt is None:
        salt = secrets.token_hex(16)
    
    password_hash = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt.encode('utf-8'),
        100000
    ).hex()
    
    return password_hash, salt


def verify_password(password: str, stored_hash: str, stored_salt: str) -> bool:
    computed_hash, _ = hash_password(password, stored_salt)
    return computed_hash == stored_hash


def generate_session_token() -> str:
    return secrets.token_hex(32)


class UserManager:
    def __init__(self):
        self._init_user_table()
        self._create_default_admin()
    
    def _init_user_table(self):
        with database._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    email TEXT,
                    role TEXT DEFAULT 'user',
                    is_active INTEGER DEFAULT 1,
                    last_login TIMESTAMP,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_users_username ON users(username)
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    session_token TEXT UNIQUE NOT NULL,
                    expires_at TIMESTAMP NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_activity TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    ip_address TEXT,
                    user_agent TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_sessions_token ON user_sessions(session_token)
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_sessions_expires ON user_sessions(expires_at)
            ''')
            
            conn.commit()
    
    def _create_default_admin(self):
        admin_exists = self.get_user_by_username('admin')
        
        if not admin_exists:
            logger.info("Creating default admin user...")
            self.create_user(
                username='admin',
                password='admin123',
                email='admin@example.com',
                role='admin'
            )
            logger.warning("Default admin created: username='admin', password='admin123'")
            logger.warning("Please change the default password immediately!")
    
    def create_user(self, username: str, password: str, email: str = "", 
                    role: str = 'user') -> Optional[int]:
        if not username or len(username) < 2:
            return None
        
        if not password or len(password) < 6:
            return None
        
        if self.get_user_by_username(username):
            return None
        
        password_hash, password_salt = hash_password(password)
        
        with database._get_connection() as conn:
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                    INSERT INTO users 
                    (username, password_hash, password_salt, email, role, is_active)
                    VALUES (?, ?, ?, ?, ?, 1)
                ''', (username, password_hash, password_salt, email, role))
                
                conn.commit()
                user_id = cursor.lastrowid
                logger.info(f"User created: {username} (ID: {user_id}, Role: {role})")
                return user_id
                
            except Exception as e:
                logger.error(f"Failed to create user: {e}")
                return None
    
    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
            row = cursor.fetchone()
            
            if row:
                return dict(row)
            return None
    
    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))
            row = cursor.fetchone()
            
            if row:
                return dict(row)
            return None
    
    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        user = self.get_user_by_username(username)
        
        if not user:
            logger.warning(f"Authentication failed: user '{username}' not found")
            return None
        
        if not user.get('is_active', 1):
            logger.warning(f"Authentication failed: user '{username}' is disabled")
            return None
        
        stored_hash = user.get('password_hash', '')
        stored_salt = user.get('password_salt', '')
        
        if verify_password(password, stored_hash, stored_salt):
            with database._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    UPDATE users SET last_login = ? WHERE id = ?
                ''', (datetime.now().isoformat(), user['id']))
                conn.commit()
            
            logger.info(f"User authenticated: {username} (ID: {user['id']})")
            return {
                'id': user['id'],
                'username': user['username'],
                'email': user.get('email', ''),
                'role': user.get('role', 'user')
            }
        else:
            logger.warning(f"Authentication failed: invalid password for user '{username}'")
            return None
    
    def change_password(self, user_id: int, old_password: str, new_password: str) -> bool:
        user = self.get_user_by_id(user_id)
        
        if not user:
            return False
        
        stored_hash = user.get('password_hash', '')
        stored_salt = user.get('password_salt', '')
        
        if not verify_password(old_password, stored_hash, stored_salt):
            return False
        
        if len(new_password) < 6:
            return False
        
        new_hash, new_salt = hash_password(new_password)
        
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE users 
                SET password_hash = ?, password_salt = ?, updated_at = ?
                WHERE id = ?
            ''', (new_hash, new_salt, datetime.now().isoformat(), user_id))
            conn.commit()
        
        logger.info(f"Password changed for user ID: {user_id}")
        return True
    
    def create_session(self, user_id: int, duration_hours: int = 24,
                       ip_address: str = "", user_agent: str = "") -> Optional[str]:
        session_token = generate_session_token()
        expires_at = datetime.now() + timedelta(hours=duration_hours)
        
        with database._get_connection() as conn:
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                    INSERT INTO user_sessions 
                    (user_id, session_token, expires_at, ip_address, user_agent)
                    VALUES (?, ?, ?, ?, ?)
                ''', (user_id, session_token, expires_at.isoformat(), ip_address, user_agent))
                
                conn.commit()
                logger.info(f"Session created for user ID: {user_id}")
                return session_token
                
            except Exception as e:
                logger.error(f"Failed to create session: {e}")
                return None
    
    def validate_session(self, session_token: str) -> Optional[Dict[str, Any]]:
        if not session_token:
            return None
        
        with database._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT s.*, u.username, u.role, u.email
                FROM user_sessions s
                JOIN users u ON s.user_id = u.id
                WHERE s.session_token = ?
            ''', (session_token,))
            
            row = cursor.fetchone()
            
            if not row:
                return None
            
            session_data = dict(row)
            
            try:
                expires_at = datetime.fromisoformat(session_data['expires_at'])
                if datetime.now() > expires_at:
                    self.invalidate_session(session_token)
                    logger.warning(f"Session expired for token: {session_token[:8]}...")
                    return None
            except (ValueError, TypeError):
                return None
            
            cursor.execute('''
                UPDATE user_sessions SET last_activity = ? WHERE session_token = ?
            ''', (datetime.now().isoformat(), session_token))
            conn.commit()
            
            return {
                'user_id': session_data['user_id'],
                'username': session_data['username'],
                'email': session_data.get('email', ''),
                'role': session_data.get('role', 'user'),
                'session_token': session_token
            }
    
    def invalidate_session(self, session_token: str) -> bool:
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM user_sessions WHERE session_token = ?', (session_token,))
            conn.commit()
            
            if cursor.rowcount > 0:
                logger.info(f"Session invalidated: {session_token[:8]}...")
                return True
            return False
    
    def invalidate_all_user_sessions(self, user_id: int) -> int:
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM user_sessions WHERE user_id = ?', (user_id,))
            conn.commit()
            
            count = cursor.rowcount
            logger.info(f"Invalidated {count} sessions for user ID: {user_id}")
            return count
    
    def cleanup_expired_sessions(self) -> int:
        with database._get_connection() as conn:
            cursor = conn.cursor()
            now = datetime.now().isoformat()
            cursor.execute('DELETE FROM user_sessions WHERE expires_at < ?', (now,))
            conn.commit()
            
            count = cursor.rowcount
            if count > 0:
                logger.info(f"Cleaned up {count} expired sessions")
            return count
    
    def update_user(self, user_id: int, **kwargs) -> bool:
        allowed_fields = ['email', 'role', 'is_active']
        updates = []
        values = []
        
        for key, value in kwargs.items():
            if key in allowed_fields:
                updates.append(f"{key} = ?")
                values.append(value)
        
        if not updates:
            return False
        
        updates.append("updated_at = ?")
        values.append(datetime.now().isoformat())
        values.append(user_id)
        
        query = f"UPDATE users SET {', '.join(updates)} WHERE id = ?"
        
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, values)
            conn.commit()
            
            return cursor.rowcount > 0
    
    def list_users(self) -> List[Dict[str, Any]]:
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT id, username, email, role, is_active, last_login, created_at
                FROM users ORDER BY id
            ''')
            rows = cursor.fetchall()
            
            return [dict(row) for row in rows]
    
    def delete_user(self, user_id: int) -> bool:
        if user_id == 1:
            logger.warning("Cannot delete default admin user (ID: 1)")
            return False
        
        self.invalidate_all_user_sessions(user_id)
        
        with database._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
            conn.commit()
            
            if cursor.rowcount > 0:
                logger.info(f"User deleted: ID {user_id}")
                return True
            return False


user_manager = UserManager()


def get_current_user() -> Optional[Dict[str, Any]]:
    if hasattr(g, 'current_user'):
        return g.current_user
    
    session_token = session.get('session_token')
    if session_token:
        user = user_manager.validate_session(session_token)
        if user:
            g.current_user = user
            return user
    
    auth_header = request.headers.get('Authorization')
    if auth_header and auth_header.startswith('Bearer '):
        session_token = auth_header.split(' ')[1]
        user = user_manager.validate_session(session_token)
        if user:
            g.current_user = user
            return user
    
    return None


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user = get_current_user()
        if not user:
            if request.is_json or request.headers.get('Accept') == 'application/json':
                return jsonify({
                    'success': False,
                    'error': 'Authentication required',
                    'redirect': '/login'
                }), 401
            return redirect(url_for('login_page'))
        
        g.current_user = user
        return f(*args, **kwargs)
    
    return decorated_function


def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user = get_current_user()
        
        if not user:
            if request.is_json or request.headers.get('Accept') == 'application/json':
                return jsonify({
                    'success': False,
                    'error': 'Authentication required',
                    'redirect': '/login'
                }), 401
            return redirect(url_for('login_page'))
        
        if user.get('role') != 'admin':
            if request.is_json or request.headers.get('Accept') == 'application/json':
                return jsonify({
                    'success': False,
                    'error': 'Admin privileges required'
                }), 403
            return "Forbidden: Admin privileges required", 403
        
        g.current_user = user
        return f(*args, **kwargs)
    
    return decorated_function


class AuthConfig:
    SESSION_DURATION_HOURS = 24
    ENABLE_AUTH = True


auth_config = AuthConfig()
