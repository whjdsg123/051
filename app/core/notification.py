import smtplib
import threading
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Dict, Any, Optional
from app.utils.config import config


class EmailNotifier:
    def __init__(self):
        self.enabled = config.get('notification.email.enabled', True)
        self.smtp_server = config.get('notification.email.smtp_server', 'smtp.gmail.com')
        self.smtp_port = config.get('notification.email.smtp_port', 587)
        self.sender_email = config.get('notification.email.sender_email', '')
        self.sender_password = config.get('notification.email.sender_password', '')
        self.receiver_email = config.get('notification.email.receiver_email', '')
        self.use_tls = config.get('notification.email.use_tls', True)
    
    def send_notification(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            return {
                'success': False,
                'error': 'Email notification is disabled',
                'method': 'email'
            }
        
        if not self.sender_email or not self.receiver_email:
            return {
                'success': False,
                'error': 'Email configuration is incomplete',
                'method': 'email'
            }
        
        try:
            subject = f"[紧急] 摔倒检测报警 - {event_data.get('camera_name', '未知摄像头')}"
            
            html_content = self._generate_html_content(event_data)
            plain_content = self._generate_plain_content(event_data)
            
            msg = MIMEMultipart('alternative')
            msg['From'] = self.sender_email
            msg['To'] = self.receiver_email
            msg['Subject'] = subject
            
            msg.attach(MIMEText(plain_content, 'plain'))
            msg.attach(MIMEText(html_content, 'html'))
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                if self.use_tls:
                    server.starttls()
                
                if self.sender_password:
                    server.login(self.sender_email, self.sender_password)
                
                server.send_message(msg)
            
            return {
                'success': True,
                'method': 'email',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'method': 'email'
            }
    
    def _generate_html_content(self, event_data: Dict[str, Any]) -> str:
        timestamp = event_data.get('timestamp', datetime.now().isoformat())
        camera_name = event_data.get('camera_name', '未知摄像头')
        confidence = event_data.get('confidence', 0.0)
        
        html = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; }}
                .header {{ background-color: #dc3545; color: white; padding: 20px; text-align: center; }}
                .content {{ padding: 20px; }}
                .info-item {{ margin: 10px 0; }}
                .label {{ font-weight: bold; color: #333; }}
                .value {{ color: #666; }}
                .warning {{ color: #dc3545; font-weight: bold; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>⚠️ 摔倒检测报警</h1>
            </div>
            <div class="content">
                <p class="warning">系统检测到可能发生摔倒事件，请立即确认！</p>
                
                <div class="info-item">
                    <span class="label">发生时间：</span>
                    <span class="value">{timestamp}</span>
                </div>
                
                <div class="info-item">
                    <span class="label">监控摄像头：</span>
                    <span class="value">{camera_name}</span>
                </div>
                
                <div class="info-item">
                    <span class="label">检测置信度：</span>
                    <span class="value">{confidence:.2%}</span>
                </div>
                
                <hr>
                <p style="color: #666; font-size: 12px;">
                    此邮件由摔倒检测系统自动发送，请勿直接回复。<br>
                    如需帮助，请联系系统管理员。
                </p>
            </div>
        </body>
        </html>
        """
        return html
    
    def _generate_plain_content(self, event_data: Dict[str, Any]) -> str:
        timestamp = event_data.get('timestamp', datetime.now().isoformat())
        camera_name = event_data.get('camera_name', '未知摄像头')
        confidence = event_data.get('confidence', 0.0)
        
        content = f"""
【摔倒检测报警通知】

⚠️ 系统检测到可能发生摔倒事件，请立即确认！

发生时间：{timestamp}
监控摄像头：{camera_name}
检测置信度：{confidence:.2%}

此邮件由摔倒检测系统自动发送，请勿直接回复。
如需帮助，请联系系统管理员。
        """
        return content


class AliyunSmsNotifier:
    def __init__(self):
        self.enabled = config.get('notification.aliyun_sms.enabled', False)
        self.access_key_id = config.get('notification.aliyun_sms.access_key_id', '')
        self.access_key_secret = config.get('notification.aliyun_sms.access_key_secret', '')
        self.sign_name = config.get('notification.aliyun_sms.sign_name', '')
        self.template_code = config.get('notification.aliyun_sms.template_code', '')
        self.phone_number = config.get('notification.aliyun_sms.phone_number', '')
    
    def send_notification(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            return {
                'success': False,
                'error': 'Aliyun SMS notification is disabled',
                'method': 'sms'
            }
        
        if not all([self.access_key_id, self.access_key_secret, 
                   self.sign_name, self.template_code, self.phone_number]):
            return {
                'success': False,
                'error': 'Aliyun SMS configuration is incomplete',
                'method': 'sms'
            }
        
        try:
            from alibabacloud_dypnsapi20170525.client import Client as DypnsapiClient
            from alibabacloud_tea_openapi import models as open_api_models
            from alibabacloud_dypnsapi20170525 import models as dypnsapi_models
            
            config_obj = open_api_models.Config(
                access_key_id=self.access_key_id,
                access_key_secret=self.access_key_secret
            )
            config_obj.endpoint = 'dypnsapi.aliyuncs.com'
            
            client = DypnsapiClient(config_obj)
            
            timestamp = event_data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            camera_name = event_data.get('camera_name', '未知摄像头')
            
            template_param = f'{{"time":"{timestamp}","location":"{camera_name}"}}'
            
            send_sms_request = dypnsapi_models.SendSmsRequest(
                phone_numbers=self.phone_number,
                sign_name=self.sign_name,
                template_code=self.template_code,
                template_param=template_param
            )
            
            response = client.send_sms(send_sms_request)
            
            if response.body.code == 'OK':
                return {
                    'success': True,
                    'method': 'sms',
                    'timestamp': datetime.now().isoformat(),
                    'biz_id': response.body.biz_id
                }
            else:
                return {
                    'success': False,
                    'error': response.body.message,
                    'method': 'sms'
                }
                
        except ImportError:
            return {
                'success': False,
                'error': 'Aliyun SMS SDK not installed',
                'method': 'sms'
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'method': 'sms'
            }


class NotificationManager:
    def __init__(self):
        self.email_notifier = EmailNotifier()
        self.sms_notifier = AliyunSmsNotifier()
        
        self._notification_history = []
    
    def send_all_notifications(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        results = {
            'timestamp': datetime.now().isoformat(),
            'notifications': []
        }
        
        email_result = self.email_notifier.send_notification(event_data)
        results['notifications'].append(email_result)
        
        sms_result = self.sms_notifier.send_notification(event_data)
        results['notifications'].append(sms_result)
        
        any_success = any(r.get('success', False) for r in results['notifications'])
        results['any_success'] = any_success
        
        if any_success:
            results['notification_type'] = 'email_and_sms' if email_result.get('success') and sms_result.get('success') else \
                                           ('email' if email_result.get('success') else 'sms')
        else:
            results['notification_type'] = 'none'
        
        self._notification_history.append(results)
        
        return results
    
    def send_email_only(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.email_notifier.send_notification(event_data)
    
    def send_sms_only(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.sms_notifier.send_notification(event_data)
    
    def is_email_enabled(self) -> bool:
        return self.email_notifier.enabled
    
    def is_sms_enabled(self) -> bool:
        return self.sms_notifier.enabled


notification_manager = NotificationManager()
