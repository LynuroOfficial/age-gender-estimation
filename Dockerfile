# Age & gender estimation web app.
# Small image: ONNX Runtime + OpenCV only, no TensorFlow.
#
#   docker build -t age-gender .
#   docker run -p 7860:7860 age-gender      -> http://localhost:7860

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

# run as a non-root user (uid 1000 is also what Hugging Face Spaces expects)
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/service

COPY requirements-app.txt .
RUN pip install --upgrade pip && pip install -r requirements-app.txt

# only what the server needs at run time
COPY --chown=app src/__init__.py src/face.py src/tracking.py src/inference.py src/
COPY --chown=app app/ app/
COPY --chown=app models/ models/
COPY --chown=app assets/face_detection_yunet_2023mar.onnx assets/

USER app
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
