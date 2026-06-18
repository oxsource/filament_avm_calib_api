#docker pull --platform linux/amd64 python:3.11-slim
#docker build --platform linux/amd64 -t opencv-server .
#docker run -d -p 9080:9080 --name opencv-server opencv-server
FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    unzip \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip \
    && pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    opencv-python-headless==4.8.0.74 numpy==1.26.4 flask

COPY opencv_server.py /app/opencv_server.py
WORKDIR /app

EXPOSE 9080

CMD ["python", "opencv_server.py"]

