# TensorRT libraries / trtexec are copied from the official NGC image,
# without keeping its full CUDA toolkit, samples, and Windows builder resources.
FROM nvcr.io/nvidia/tensorrt:25.11-py3 AS trt

# Pin bookworm (glibc 2.36): newer Debian trixie glibc rejects TensorRT builder resource's executable stack
FROM python:3.11-slim-bookworm AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/* && \
    python -m venv /venv && \
    /venv/bin/pip install --upgrade pip

COPY requirements.txt .
# Pin torch to the CUDA 13.0 build matching TensorRT 10.14.1 (driver >= 580); supports Blackwell sm_120
RUN /venv/bin/pip install --no-cache-dir torch==2.14.1 torchaudio==2.11.1
RUN /venv/bin/pip install --no-cache-dir -r requirements.txt
# TensorRT 10.14.1 Python bindings for cp311, matching the libraries copied from the NGC stage.
# Do not install tensorrt-cu12 here: its sdist pulls the huge tensorrt-cu12-libs wheel.
RUN /venv/bin/pip install --no-cache-dir --no-deps tensorrt-cu12-bindings==10.14.1.48.post1 && \
    mkdir -p /venv/lib/python3.11/site-packages/tensorrt && \
    printf 'from tensorrt_bindings import *\nfrom tensorrt_bindings import __version__\n' \
        > /venv/lib/python3.11/site-packages/tensorrt/__init__.py

# ============ runtime ============
FROM python:3.11-slim-bookworm

WORKDIR /app

COPY --from=builder /venv /venv

# TensorRT runtime + per-architecture engine builder resources (Linux only, sm75..sm120 + ptx)
COPY --from=trt \
    /usr/lib/x86_64-linux-gnu/libnvinfer.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvonnxparser.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_dispatch.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_ptx.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_sm75.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_sm80.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_sm86.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_sm89.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_sm90.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_sm100.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_sm120.so.10.14.1 \
    /usr/lib/x86_64-linux-gnu/
COPY --from=trt /opt/tensorrt/bin/trtexec /usr/local/bin/trtexec

ENV PATH="/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN ln -s libnvinfer.so.10.14.1 /usr/lib/x86_64-linux-gnu/libnvinfer.so.10 && \
    ln -s libnvinfer_plugin.so.10.14.1 /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.10 && \
    ln -s libnvonnxparser.so.10.14.1 /usr/lib/x86_64-linux-gnu/libnvonnxparser.so.10 && \
    ln -s libnvinfer_dispatch.so.10.14.1 /usr/lib/x86_64-linux-gnu/libnvinfer_dispatch.so.10 && \
    for sm in ptx sm75 sm80 sm86 sm89 sm90 sm100 sm120; do \
        ln -s libnvinfer_builder_resource_${sm}.so.10.14.1 \
            /usr/lib/x86_64-linux-gnu/do_not_link_against_nvinfer_builder_resource_${sm}; \
    done && \
    { find /venv/lib/python3.11/site-packages/nvidia -maxdepth 2 -type d -name lib 2>/dev/null; \
      find /venv/lib/python3.11/site-packages/cuda -maxdepth 3 -type d -name lib 2>/dev/null; } \
        > /etc/ld.so.conf.d/torch-cuda.conf && \
    ldconfig

COPY . .

# 将 nltk_data, G2PWModel, pretrained_models 从 assets 目录链接到正确的位置
RUN ln -s /app/assets/nltk_data /venv/nltk_data && \
    ln -s /app/assets/G2PWModel /app/GPT_SoVITS/text/G2PWModel && \
    ln -s /app/assets/pretrained_models /app/pretrained_models && \
    chmod +x /app/docker/entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/app/docker/entrypoint.sh"]
