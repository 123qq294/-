FROM python:3.10-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120

# 国内 PyPI 镜像，避免构建时访问境外源超时
RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ \
 && pip config set global.trusted-host mirrors.aliyun.com

# CPU 版 torch 走阿里云 wheel 镜像，避免拉取 CUDA 依赖导致镜像过大/下载失败
RUN pip install --no-cache-dir -f https://mirrors.aliyun.com/pytorch-wheels/cpu/ torch==2.4.1+cpu \
 && pip install --no-cache-dir "numpy<2" flask sacrebleu sentencepiece

COPY app.py translation_engine.py index.html app.js styles.css ./
COPY checkpoints ./checkpoints
COPY data ./data

ENV HOST=0.0.0.0 \
    PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]
