FROM python:3.10-slim

LABEL maintainer="Fall Detection System"
LABEL description="基于YOLOv8的行人摔倒检测与报警系统"

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgthread-2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN pip install --no-cache-dir \
    torch \
    torchvision \
    --index-url https://download.pytorch.org/whl/cpu

COPY . .

RUN mkdir -p /app/data/screenshots \
    /app/data/videos \
    /app/data/database \
    /app/models

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5000/api/status || exit 1

VOLUME ["/app/data", "/app/models"]

CMD ["python", "main.py"]
