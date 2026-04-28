#!/usr/bin/env python3
"""
行人摔倒检测与报警系统
基于YOLOv8的智能监控系统
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.web.routes import create_app
from app.utils.config import config


def check_dependencies():
    required_packages = [
        ('ultralytics', 'YOLOv8检测框架'),
        ('cv2', 'OpenCV图像处理库'),
        ('flask', 'Flask Web框架'),
        ('flask_cors', 'Flask CORS支持'),
        ('numpy', 'NumPy数值计算库'),
        ('PIL', 'Pillow图像处理库'),
        ('yaml', 'PyYAML配置解析库')
    ]
    
    missing = []
    
    for pkg, desc in required_packages:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(f"{pkg} ({desc})")
    
    if missing:
        print("⚠️  以下依赖包未安装:")
        for pkg in missing:
            print(f"   - {pkg}")
        print("\n请运行以下命令安装依赖:")
        print("   pip install -r requirements.txt")
        return False
    
    return True


def main():
    print("=" * 60)
    print("👁️  行人摔倒检测与报警系统")
    print("=" * 60)
    
    print("\n📦 检查系统依赖...")
    if not check_dependencies():
        sys.exit(1)
    print("✅  依赖检查通过")
    
    print("\n🔧 加载系统配置...")
    print(f"   - 系统名称: {config.get('system.name', 'Fall Detection System')}")
    print(f"   - 调试模式: {'开启' if config.get('system.debug', True) else '关闭'}")
    print(f"   - 检测模型: {config.get('detection.model', 'yolov8n-pose.pt')}")
    print(f"   - 数据库路径: {config.get('database.path', 'data/database/fall_events.db')}")
    
    print("\n🚀 启动Web服务...")
    
    app = create_app()
    
    host = config.get('web.host', '0.0.0.0')
    port = config.get('web.port', 5000)
    debug = config.get('web.debug', True)
    
    print(f"   - 服务地址: http://{host}:{port}")
    print(f"   - 本地访问: http://localhost:{port}")
    print(f"   - 调试模式: {'开启' if debug else '关闭'}")
    
    print("\n" + "=" * 60)
    print("📋 功能说明:")
    print("=" * 60)
    print("1. 实时监控 - 支持摄像头视频流实时检测")
    print("2. 摔倒检测 - 基于YOLOv8姿态估计分析人体特征")
    print("   - 宽高比检测")
    print("   - 头部高度变化分析")
    print("   - 躯干倾斜角计算")
    print("3. 报警机制 - 检测到摔倒后自动")
    print("   - 前端弹窗报警")
    print("   - 抓拍画面保存")
    print("   - 截取前后视频片段")
    print("4. 通知服务 - 支持")
    print("   - 阿里云短信服务")
    print("   - SMTP邮件通知")
    print("5. 历史记录 - SQLite数据库存储，支持检索回放")
    print("6. 高级功能 - ")
    print("   - 检测区域设定（避开隐私区域）")
    print("   - 多路摄像头轮询检测")
    print("=" * 60)
    
    print("\n🎯 正在启动服务器... 按 Ctrl+C 停止服务\n")
    
    try:
        app.run(
            host=host,
            port=port,
            debug=debug,
            threaded=True,
            use_reloader=False
        )
    except KeyboardInterrupt:
        print("\n\n🛑 收到停止信号，正在关闭服务器...")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 服务器启动失败: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
