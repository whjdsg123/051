import os
import smtplib
import threading
import time
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime
from typing import Dict, Any, Optional, List
import logging
from queue import Queue
from app.utils.config import config


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class EmailNotifier:
    def __init__(self):
        self._reload_config()
        self._lock = threading.Lock()
        self._max_retries = 3
        self._retry_delay = 2
    
    def _reload_config(self):
        self.enabled = config.get('notification.email.enabled', True)
        self.smtp_server = config.get('notification.email.smtp_server', 'smtp.gmail.com')
        self.smtp_port = config.get('notification.email.smtp_port', 587)
        self.sender_email = config.get('notification.email.sender_email', '')
        self.sender_password = config.get('notification.email.sender_password', '')
        self.receiver_email = config.get('notification.email.receiver_email', '')
        self.use_tls = config.get('notification.email.use_tls', True)
        self.use_ssl = config.get('notification.email.use_ssl', False)
        self.timeout = config.get('notification.email.timeout', 10)
    
    def update_config(self, new_config: Dict[str, Any]):
        with self._lock:
            if 'enabled' in new_config:
                config._config.setdefault('notification', {}).setdefault('email', {})['enabled'] = new_config['enabled']
            if 'smtp_server' in new_config:
                config._config['notification']['email']['smtp_server'] = new_config['smtp_server']
            if 'smtp_port' in new_config:
                config._config['notification']['email']['smtp_port'] = new_config['smtp_port']
            if 'sender_email' in new_config:
                config._config['notification']['email']['sender_email'] = new_config['sender_email']
            if 'sender_password' in new_config:
                config._config['notification']['email']['sender_password'] = new_config['sender_password']
            if 'receiver_email' in new_config:
                config._config['notification']['email']['receiver_email'] = new_config['receiver_email']
            self._reload_config()
    
    def get_config(self) -> Dict[str, Any]:
        return {
            'enabled': self.enabled,
            'smtp_server': self.smtp_server,
            'smtp_port': self.smtp_port,
            'sender_email': self.sender_email,
            'receiver_email': self.receiver_email,
            'use_tls': self.use_tls,
            'use_ssl': self.use_ssl
        }
    
    def send_notification(self, event_data: Dict[str, Any], 
                          attachment_paths: List[str] = None) -> Dict[str, Any]:
        with self._lock:
            if not self.enabled:
                logger.warning("Email notification is disabled")
                return {
                    'success': False,
                    'error': 'Email notification is disabled',
                    'method': 'email'
                }
            
            if not self.sender_email or not self.receiver_email:
                logger.error("Email configuration is incomplete")
                return {
                    'success': False,
                    'error': 'Email configuration is incomplete: sender or receiver email not set',
                    'method': 'email'
                }
            
            for attempt in range(self._max_retries):
                try:
                    result = self._send_email_internal(event_data, attachment_paths)
                    if result['success']:
                        logger.info(f"Email sent successfully to {self.receiver_email}")
                        return result
                    
                    logger.warning(f"Email send attempt {attempt + 1} failed: {result.get('error')}")
                    
                except Exception as e:
                    logger.error(f"Email send attempt {attempt + 1} exception: {e}")
                
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (attempt + 1))
            
            return {
                'success': False,
                'error': f'Failed after {self._max_retries} attempts',
                'method': 'email'
            }
    
    def _send_email_internal(self, event_data: Dict[str, Any], 
                             attachment_paths: List[str] = None) -> Dict[str, Any]:
        camera_name = event_data.get('camera_name', '未知摄像头')
        subject = f"[紧急] 摔倒检测报警 - {camera_name}"
        
        html_content = self._generate_html_content(event_data)
        plain_content = self._generate_plain_content(event_data)
        
        msg = MIMEMultipart('alternative')
        msg['From'] = self.sender_email
        msg['To'] = self.receiver_email
        msg['Subject'] = subject
        msg['Date'] = datetime.now().strftime('%a, %d %b %Y %H:%M:%S +0800')
        
        msg.attach(MIMEText(plain_content, 'plain', 'utf-8'))
        msg.attach(MIMEText(html_content, 'html', 'utf-8'))
        
        if attachment_paths:
            for attachment_path in attachment_paths:
                if attachment_path and os.path.exists(attachment_path):
                    try:
                        part = MIMEBase('application', 'octet-stream')
                        with open(attachment_path, 'rb') as f:
                            part.set_payload(f.read())
                        encoders.encode_base64(part)
                        
                        filename = os.path.basename(attachment_path)
                        part.add_header(
                            'Content-Disposition',
                            f'attachment; filename="{filename}"'
                        )
                        msg.attach(part)
                        logger.info(f"Added attachment: {filename}")
                    except Exception as e:
                        logger.error(f"Failed to add attachment {attachment_path}: {e}")
        
        context = ssl.create_default_context()
        
        try:
            if self.use_ssl:
                with smtplib.SMTP_SSL(
                    self.smtp_server, 
                    self.smtp_port, 
                    context=context,
                    timeout=self.timeout
                ) as server:
                    if self.sender_password:
                        server.login(self.sender_email, self.sender_password)
                    server.send_message(msg)
                    
            elif self.use_tls:
                with smtplib.SMTP(
                    self.smtp_server, 
                    self.smtp_port,
                    timeout=self.timeout
                ) as server:
                    server.ehlo()
                    server.starttls(context=context)
                    server.ehlo()
                    if self.sender_password:
                        server.login(self.sender_email, self.sender_password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(
                    self.smtp_server, 
                    self.smtp_port,
                    timeout=self.timeout
                ) as server:
                    if self.sender_password:
                        server.login(self.sender_email, self.sender_password)
                    server.send_message(msg)
            
            return {
                'success': True,
                'method': 'email',
                'timestamp': datetime.now().isoformat(),
                'receiver': self.receiver_email
            }
            
        except smtplib.SMTPAuthenticationError:
            return {
                'success': False,
                'error': 'SMTP authentication failed - check username/password',
                'method': 'email'
            }
        except smtplib.SMTPConnectError:
            return {
                'success': False,
                'error': 'SMTP connection failed - check server/port',
                'method': 'email'
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'method': 'email'
            }
    
    def _generate_html_content(self, event_data: Dict[str, Any]) -> str:
        timestamp = event_data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        camera_name = event_data.get('camera_name', '未知摄像头')
        confidence = event_data.get('confidence', 0.0)
        camera_id = event_data.get('camera_id', 0)
        
        html = f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <style>
                body {{ 
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; 
                    line-height: 1.6;
                    margin: 0;
                    padding: 0;
                    background-color: #f5f7fa;
                }}
                .email-container {{
                    max-width: 600px;
                    margin: 0 auto;
                    background-color: #ffffff;
                    border-radius: 12px;
                    overflow: hidden;
                    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
                }}
                .header {{ 
                    background: linear-gradient(135deg, #dc3545 0%, #c82333 100%);
                    color: white; 
                    padding: 24px; 
                    text-align: center;
                }}
                .header h1 {{
                    margin: 0;
                    font-size: 24px;
                    font-weight: 600;
                }}
                .header .warning-icon {{
                    font-size: 48px;
                    margin-bottom: 12px;
                }}
                .content {{ 
                    padding: 32px 24px;
                }}
                .alert-box {{
                    background-color: #fff5f5;
                    border-left: 4px solid #dc3545;
                    padding: 16px 20px;
                    margin-bottom: 24px;
                    border-radius: 0 8px 8px 0;
                }}
                .alert-box p {{
                    margin: 0;
                    color: #c53030;
                    font-weight: 600;
                    font-size: 16px;
                }}
                .info-grid {{
                    display: grid;
                    gap: 16px;
                }}
                .info-item {{ 
                    padding: 16px;
                    background-color: #f8fafc;
                    border-radius: 8px;
                    border: 1px solid #e2e8f0;
                }}
                .info-item .label {{ 
                    display: block;
                    font-size: 12px;
                    color: #718096;
                    font-weight: 500;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                    margin-bottom: 4px;
                }}
                .info-item .value {{ 
                    display: block;
                    font-size: 16px;
                    color: #2d3748;
                    font-weight: 600;
                }}
                .confidence-high {{ color: #e53e3e; }}
                .footer {{
                    background-color: #f7fafc;
                    padding: 20px 24px;
                    border-top: 1px solid #e2e8f0;
                }}
                .footer p {{
                    margin: 0;
                    color: #718096;
                    font-size: 12px;
                    line-height: 1.5;
                }}
                .btn {{
                    display: inline-block;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 12px 24px;
                    text-decoration: none;
                    border-radius: 8px;
                    font-weight: 600;
                    margin-top: 20px;
                }}
            </style>
        </head>
        <body>
            <div class="email-container">
                <div class="header">
                    <div class="warning-icon">⚠️</div>
                    <h1>摔倒检测报警</h1>
                </div>
                <div class="content">
                    <div class="alert-box">
                        <p>系统检测到可能发生摔倒事件，请立即确认！</p>
                    </div>
                    
                    <div class="info-grid">
                        <div class="info-item">
                            <span class="label">发生时间</span>
                            <span class="value">{timestamp}</span>
                        </div>
                        <div class="info-item">
                            <span class="label">监控摄像头</span>
                            <span class="value">{camera_name} (ID: {camera_id})</span>
                        </div>
                        <div class="info-item">
                            <span class="label">检测置信度</span>
                            <span class="value confidence-high">{confidence:.2%}</span>
                        </div>
                    </div>
                    
                    <p style="text-align: center; margin-top: 24px;">
                        <a href="http://localhost:5000" class="btn">查看监控系统</a>
                    </p>
                </div>
                <div class="footer">
                    <p>此邮件由摔倒检测系统自动发送，请勿直接回复。</p>
                    <p style="margin-top: 8px;">如需帮助，请联系系统管理员。</p>
                </div>
            </div>
        </body>
        </html>
        """
        return html
    
    def _generate_plain_content(self, event_data: Dict[str, Any]) -> str:
        timestamp = event_data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        camera_name = event_data.get('camera_name', '未知摄像头')
        confidence = event_data.get('confidence', 0.0)
        camera_id = event_data.get('camera_id', 0)
        
        content = f"""
{'='*60}
                    【摔倒检测报警通知】
{'='*60}

⚠️ 重要提示：系统检测到可能发生摔倒事件！

【事件详情】
• 发生时间：{timestamp}
• 监控摄像头：{camera_name} (ID: {camera_id})
• 检测置信度：{confidence:.2%}

【建议操作】
1. 立即查看监控画面确认情况
2. 如需帮助，请及时联系相关人员
3. 确认安全后，可在系统中标记事件

访问监控系统：http://localhost:5000

{'='*60}
此邮件由摔倒检测系统自动发送
如需取消订阅，请联系系统管理员
{'='*60}
        """
        return content


class AliyunSmsNotifier:
    def __init__(self):
        self._reload_config()
        self._lock = threading.Lock()
        self._max_retries = 3
        self._retry_delay = 2
    
    def _reload_config(self):
        self.enabled = config.get('notification.aliyun_sms.enabled', False)
        self.access_key_id = config.get('notification.aliyun_sms.access_key_id', '')
        self.access_key_secret = config.get('notification.aliyun_sms.access_key_secret', '')
        self.sign_name = config.get('notification.aliyun_sms.sign_name', '')
        self.template_code = config.get('notification.aliyun_sms.template_code', '')
        self.phone_number = config.get('notification.aliyun_sms.phone_number', '')
        self.endpoint = config.get('notification.aliyun_sms.endpoint', 'dysmsapi.aliyuncs.com')
    
    def update_config(self, new_config: Dict[str, Any]):
        with self._lock:
            if 'enabled' in new_config:
                config._config.setdefault('notification', {}).setdefault('aliyun_sms', {})['enabled'] = new_config['enabled']
            if 'access_key_id' in new_config:
                config._config['notification']['aliyun_sms']['access_key_id'] = new_config['access_key_id']
            if 'access_key_secret' in new_config:
                config._config['notification']['aliyun_sms']['access_key_secret'] = new_config['access_key_secret']
            if 'sign_name' in new_config:
                config._config['notification']['aliyun_sms']['sign_name'] = new_config['sign_name']
            if 'template_code' in new_config:
                config._config['notification']['aliyun_sms']['template_code'] = new_config['template_code']
            if 'phone_number' in new_config:
                config._config['notification']['aliyun_sms']['phone_number'] = new_config['phone_number']
            self._reload_config()
    
    def get_config(self) -> Dict[str, Any]:
        return {
            'enabled': self.enabled,
            'access_key_id': self.access_key_id[:8] + '...' if self.access_key_id else '',
            'sign_name': self.sign_name,
            'template_code': self.template_code,
            'phone_number': self.phone_number,
            'endpoint': self.endpoint
        }
    
    def send_notification(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if not self.enabled:
                logger.warning("Aliyun SMS notification is disabled")
                return {
                    'success': False,
                    'error': 'Aliyun SMS notification is disabled',
                    'method': 'sms'
                }
            
            required_fields = [
                self.access_key_id, 
                self.access_key_secret, 
                self.sign_name, 
                self.template_code, 
                self.phone_number
            ]
            
            if not all(required_fields):
                missing = []
                if not self.access_key_id:
                    missing.append('access_key_id')
                if not self.access_key_secret:
                    missing.append('access_key_secret')
                if not self.sign_name:
                    missing.append('sign_name')
                if not self.template_code:
                    missing.append('template_code')
                if not self.phone_number:
                    missing.append('phone_number')
                
                logger.error(f"Aliyun SMS configuration incomplete: missing {', '.join(missing)}")
                return {
                    'success': False,
                    'error': f'Aliyun SMS configuration incomplete: missing {", ".join(missing)}',
                    'method': 'sms'
                }
            
            for attempt in range(self._max_retries):
                try:
                    result = self._send_sms_internal(event_data)
                    if result['success']:
                        logger.info(f"SMS sent successfully to {self.phone_number}")
                        return result
                    
                    logger.warning(f"SMS send attempt {attempt + 1} failed: {result.get('error')}")
                    
                except Exception as e:
                    logger.error(f"SMS send attempt {attempt + 1} exception: {e}")
                
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (attempt + 1))
            
            return {
                'success': False,
                'error': f'Failed after {self._max_retries} attempts',
                'method': 'sms'
            }
    
    def _send_sms_internal(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        try:
            try:
                from alibabacloud_dysmsapi20170525.client import Client as DysmsapiClient
                from alibabacloud_tea_openapi import models as open_api_models
                from alibabacloud_dysmsapi20170525 import models as dysmsapi_models
            except ImportError:
                return {
                    'success': False,
                    'error': 'Aliyun SMS SDK not installed. Please install: pip install alibabacloud_dysmsapi20170525',
                    'method': 'sms'
                }
            
            config_obj = open_api_models.Config(
                access_key_id=self.access_key_id,
                access_key_secret=self.access_key_secret
            )
            config_obj.endpoint = self.endpoint
            
            client = DysmsapiClient(config_obj)
            
            timestamp = event_data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            camera_name = event_data.get('camera_name', '未知位置')
            confidence = event_data.get('confidence', 0.0)
            
            import json
            template_param = json.dumps({
                'time': timestamp,
                'location': camera_name,
                'confidence': f'{confidence:.0%}'
            }, ensure_ascii=False)
            
            send_sms_request = dysmsapi_models.SendSmsRequest(
                phone_numbers=self.phone_number,
                sign_name=self.sign_name,
                template_code=self.template_code,
                template_param=template_param
            )
            
            response = client.send_sms(send_sms_request)
            
            if response.body and response.body.code == 'OK':
                return {
                    'success': True,
                    'method': 'sms',
                    'timestamp': datetime.now().isoformat(),
                    'biz_id': response.body.biz_id,
                    'receiver': self.phone_number
                }
            else:
                error_msg = response.body.message if response.body else 'Unknown error'
                return {
                    'success': False,
                    'error': f'SMS API error: {error_msg}',
                    'method': 'sms'
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'method': 'sms'
            }


class AsyncNotificationWorker:
    def __init__(self):
        self._queue: Queue = Queue()
        self._thread: Optional[threading.Thread] = None
        self._running: bool = False
        self._email_notifier = EmailNotifier()
        self._sms_notifier = AliyunSmsNotifier()
    
    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()
        logger.info("Async notification worker started")
    
    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        logger.info("Async notification worker stopped")
    
    def queue_notification(self, event_data: Dict[str, Any], 
                           attachment_paths: List[str] = None,
                           send_email: bool = True,
                           send_sms: bool = True):
        self._queue.put({
            'event_data': event_data,
            'attachment_paths': attachment_paths or [],
            'send_email': send_email,
            'send_sms': send_sms
        })
        logger.info("Notification queued")
    
    def _worker_loop(self):
        while self._running:
            try:
                item = self._queue.get(timeout=1.0)
                if item is None:
                    continue
                
                event_data = item['event_data']
                attachment_paths = item['attachment_paths']
                send_email = item['send_email']
                send_sms = item['send_sms']
                
                results = []
                
                if send_email:
                    email_result = self._email_notifier.send_notification(event_data, attachment_paths)
                    results.append(email_result)
                
                if send_sms:
                    sms_result = self._sms_notifier.send_notification(event_data)
                    results.append(sms_result)
                
                logger.info(f"Notification processing complete. Results: {results}")
                
            except Exception:
                continue


class NotificationManager:
    def __init__(self):
        self.email_notifier = EmailNotifier()
        self.sms_notifier = AliyunSmsNotifier()
        self._async_worker = AsyncNotificationWorker()
        self._notification_history: List[Dict[str, Any]] = []
        self._max_history = 100
    
    def start_async(self):
        self._async_worker.start()
    
    def stop_async(self):
        self._async_worker.stop()
    
    def send_all_notifications(self, event_data: Dict[str, Any],
                                attachment_paths: List[str] = None,
                                async_mode: bool = True) -> Dict[str, Any]:
        if async_mode:
            self._async_worker.queue_notification(
                event_data=event_data,
                attachment_paths=attachment_paths,
                send_email=self.email_notifier.enabled,
                send_sms=self.sms_notifier.enabled
            )
            return {
                'success': True,
                'queued': True,
                'timestamp': datetime.now().isoformat(),
                'message': 'Notification queued for async delivery'
            }
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'notifications': []
        }
        
        email_result = self.email_notifier.send_notification(event_data, attachment_paths)
        results['notifications'].append(email_result)
        
        sms_result = self.sms_notifier.send_notification(event_data)
        results['notifications'].append(sms_result)
        
        any_success = any(r.get('success', False) for r in results['notifications'])
        results['any_success'] = any_success
        
        if any_success:
            email_ok = email_result.get('success')
            sms_ok = sms_result.get('success')
            if email_ok and sms_ok:
                results['notification_type'] = 'email_and_sms'
            elif email_ok:
                results['notification_type'] = 'email'
            else:
                results['notification_type'] = 'sms'
        else:
            results['notification_type'] = 'none'
        
        self._add_to_history(results)
        
        return results
    
    def send_email_only(self, event_data: Dict[str, Any], 
                        attachment_paths: List[str] = None) -> Dict[str, Any]:
        result = self.email_notifier.send_notification(event_data, attachment_paths)
        self._add_to_history({'notifications': [result]})
        return result
    
    def send_sms_only(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        result = self.sms_notifier.send_notification(event_data)
        self._add_to_history({'notifications': [result]})
        return result
    
    def is_email_enabled(self) -> bool:
        return self.email_notifier.enabled
    
    def is_sms_enabled(self) -> bool:
        return self.sms_notifier.enabled
    
    def get_config(self) -> Dict[str, Any]:
        return {
            'email': self.email_notifier.get_config(),
            'sms': self.sms_notifier.get_config()
        }
    
    def update_email_config(self, new_config: Dict[str, Any]):
        self.email_notifier.update_config(new_config)
    
    def update_sms_config(self, new_config: Dict[str, Any]):
        self.sms_notifier.update_config(new_config)
    
    def test_email(self, test_message: str = "这是一封测试邮件") -> Dict[str, Any]:
        test_event = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'camera_name': '测试摄像头',
            'camera_id': 0,
            'confidence': 0.95
        }
        return self.email_notifier.send_notification(test_event)
    
    def test_sms(self) -> Dict[str, Any]:
        test_event = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'camera_name': '测试位置',
            'camera_id': 0,
            'confidence': 0.95
        }
        return self.sms_notifier.send_notification(test_event)
    
    def _add_to_history(self, result: Dict[str, Any]):
        self._notification_history.append(result)
        if len(self._notification_history) > self._max_history:
            self._notification_history.pop(0)
    
    def get_history(self) -> List[Dict[str, Any]]:
        return self._notification_history.copy()


notification_manager = NotificationManager()
