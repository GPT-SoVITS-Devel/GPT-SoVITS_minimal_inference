<div align="center">

# ⚡ GPT-SoVITS Minimal Inference

**High-Performance | Production-Ready | Zero-Copy Pipeline**

[![License](https://img.shields.io/badge/license-apache-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-green.svg)](https://www.python.org/)
[![GPU](https://img.shields.io/badge/CUDA-12.6+-orange.svg)](https://developer.nvidia.com/cuda-zone)
[![ONNX](https://img.shields.io/badge/ONNX-Optimized-brightgreen.svg)](https://onnxruntime.ai/)
[![TensorRT](https://img.shields.io/badge/TensorRT-Enabled-76B900.svg)](https://developer.nvidia.com/tensorrt)

[简体中文](./README_zh.md) | [English](./README.md)

**"Not just a refactor, but a deep squeeze of GPT-SoVITS potential."**

---
**Engineered for Speed**: A completely refactored inference engine for GPT-SoVITS, featuring ONNX/TensorRT support,
KV-Cache optimization, and zero-copy streaming.
</div>

---

## 🌟 Core Vision

We ain't here to nerf your model accuracy or break your production setup with retraining nonsense. We are here to smash
those bottlenecks into oblivion.

Our goal is simple: **Make GPU go brrr**. We strive for: **Fast AF 🏎️**, **Space-Time Tradeoff ⚖️**, **Compatible AF 🤝
**, and **Portable 🌍**. No cap, just pure speed. 😤

## 🚀 Performance Benchmarks

*Environment: I7 12700 | RTX 2080TI (22G) | CUDA 12.9 | FP16 Precision*

| Metric                      | Native PyTorch(Original Project) | Native PyTorch(This Project) | ONNX        | ONNX Stream | TensorRT (fitted)          |
|:----------------------------|:---------------------------------|:-----------------------------|:------------|:------------|:---------------------|
| **First Token Latency (↓)** | 5.417s                           | 2.424 s                      | 2.683 s     | **1.000 s** | 2.022 s              |
| **Inference Speed (↑)**     | 148.65 tokens/s                  | 144.8 tok/s                  | 172.4 tok/s | 167.5 tok/s | **291.6 tok/s** (🤯) |
| **RTF (↓)**                 | 0.5229                           | 0.3434                       | 0.3325      | 0.3100      | **0.2096**           |
| **VRAM Usage (↓)**          | 3 G                              | 2.8 G                        | 3.9 G       | 4.5 G       | 3.4 G                |

---

## 🛠️ Deep Analysis: Why Refactor?

### 1. Eliminating Dynamic Graph & Python Overhead

The original `GPT-SoVITS` is based on PyTorch dynamic graphs. During the AR decoding stage, generating each token incurs
significant Python interpreter scheduling overhead. In long-text scenarios, this linear accumulation of latency is a
nightmare for production.

### 2. Extreme VRAM Management Optimization

* **KV-Cache Pre-allocation**: Avoids the "idling" and frequent memory copies caused by `torch.cat` after ONNX export.
* **Static Dimension Alignment**: Optimized for TensorRT to ensure stable static execution plans and avoid re-build
  issues caused by dynamic shapes.

---

## 💎 Core Optimizations

### 1. "Surgical" Operator Rewriting

We decoupled the GPT model into two independent computational graphs:

* **`GPTEncoder` (Context Phase)**: Processes prompts and BERT features in one go.
* **`GPTStep` (Decoding Phase)**: Executes single-step decoding with $O(1)$ complexity and sinks **Top-K Sampling** into
  the ONNX graph, drastically reducing GPU->CPU data transfer.

### 2. Full Pipeline Zero-Copy

Utilizing ONNX Runtime's `IOBinding` technology:

* **VRAM Residency**: Input/output are bound directly to VRAM addresses. The `new_k_cache` from the previous round is
  used directly as the next round's input, eliminating PCIe bandwidth bottlenecks.

### 3. Artifact-Free Streaming

Original **Lookahead + History Window** mechanism:

* Performs linear weighted fusion (Cross-Fade) at chunk boundaries, completely eliminating the "clicking" sounds common
  in traditional streaming inference.

---

## 🏁 Quick Start

### 1. Export Model

```bash
python export_onnx.py \
    --gpt_path "pretrained_models\GPT_weights_v2ProPlus/firefly_v2_pp-e25.ckpt"
    --sovits_path "pretrained_models\SoVITS_weights_v2ProPlus/firefly_v2_pp_e10_s590.pth"
    --cnhubert_base_path pretrained_models\chinese-hubert-base
    --bert_path pretrained_models\chinese-roberta-wwm-ext-large
    --output_dir  "onnx_export/firefly_v2_proplus"
    --max_len 1000 # Reducing the size of the GPU can speed up throughput and decrease the pre-allocated video memory, but it requires parameter modification. Generally speaking, 1000 can find a relatively acceptable balance in most scenarios (text of varying lengths).
```

### 2. FP16 Optimization (Optional)

```bash
python onnx_to_fp16.py \
    --input_dir "onnx_export/firefly_v2_proplus" \
    --output_dir "onnx_export/firefly_v2_proplus_fp16"
```

### 3. Run High-Performance Inference

```bash
# Pure streaming inference
python run_onnx_streaming_inference.py \
    --onnx_dir onnx_export/firefly_v2_proplus_fp16 \
    --ref_audio "pretrained_models\看，这尊雕像就是匹诺康尼大名鼎鼎的卡通人物钟表小子.wav" \
    --ref_text "看，这尊雕像就是匹诺康尼大名鼎鼎的卡通人物“钟表小子" \
    --ref_lang "zh" \
    --text "范肖有一项奇特的能力，可以把自己的运气像钱一样攒起来用。攒的越多，越能撞大运。比如攒一个月，就能中彩票。那么，攒到极限会发生什么呢？"
     --lang "zh" --output "out_onnx_stream.wav"

# Launch full-featured WebUI
python run_optimized_inference.py --onnx_dir onnx_export/firefly_v2_proplus_fp16 --webui
```

### Export TensorRT Engine

> Note: Compiling TRT engines takes time and must be done for each specific hardware/CUDA/TRT version combination.

```bash
# Auto-detect GPU VRAM and select optimal shape profile
python onnx2trt.py \
    --input_dir onnx_export/firefly_v2_proplus_fp16 \
    --output_dir onnx_export/firefly_v2_proplus_fp16

# For VRAM-constrained GPUs, use a tighter profile
python onnx2trt.py \
    --input_dir onnx_export/firefly_v2_proplus_fp16 \
    --output_dir onnx_export/firefly_v2_proplus_fp16 \
    --shape_profile fitted --opt_level 2

# See all options
python onnx2trt.py --help
```

Available shape profiles:

| Profile | sovits max sem | Max audio/seg | Recommended VRAM  |
|---------|---------------|---------------|-------------------|
| `small` | 150 | ~6s | <=12GB            |
| `fitted` | 250 | ~10s | 8-24GB (profiled) |
| `medium` | 400 | ~16s | 16-24GB (default) |
| `large` | 1000 | ~40s | >=32GB            |

> Tip: Run inference with ONNX first to collect a **Shape Profile Summary**, then choose the best profile. The `fitted` profile is optimized based on real profiling data.

---

## 🌐 API Service

If you're tired of staring at the terminal or want your backend to talk to this beast directly, we've squeezed out an **OpenAI-compatible** API service with streaming support. It's basically "Plug and Play".

*   **PyTorch (Stable)**: `python api_server.py` (Port 8000, for the traditionalists)
*   **ONNX (Turbo)**: `python api_server_onnx.py` (Port 8001, CPU users' salvation, easy deployment)
*   **TensorRT (Godspeed)**: `python api_server_trt.py` (Port 8002, GPU screaming, performance peaking)

👉 **[Check the API Documentation](./API_USAGE.md)** — Please, just read the docs. I beg you. Everything is in there.

---

## 🐳 Docker Deployment

> ℹ️ **Note**: The pre-built GPU image supports PyTorch / ONNX / TensorRT API services (the PyTorch server is used by default; set `API_SERVER=onnx` or `API_SERVER=trt` to switch). The CPU image supports PyTorch and ONNX. No separate TRT image is needed.

Deploy quickly using pre-built Docker images (GPU / CPU supported).

---

### Run with Pre-built Images (Recommended)

#### 1. Pull Pre-built Images

```bash
# GPU version
docker pull ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest

# CPU version
docker pull ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest-cpu
```

---

#### 2. Run API Service

##### GPU

```bash
docker run -d \
  --gpus all \
  -p 8000:8000 \
  -v /path/to/host/config:/app/config \
  -v /path/to/host/models:/path/to/models \
  ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest
```

##### CPU

```bash
docker run -d \
  -p 8000:8000 \
  -v /path/to/host/config:/app/config \
  -v /path/to/host/models:/path/to/models \
  ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest-cpu
```

##### ONNX (GPU / CPU)

ONNX inference requires a pre-exported ONNX model directory (see "Export Model" above). Mount it into the container and set `onnx_path` for the voice in `voices.json`:

```bash
# GPU (automatically uses CUDAExecutionProvider when CUDA is available in the container)
docker run -d \
  --gpus all \
  -e API_SERVER=onnx \
  -p 8000:8000 \
  -v /path/to/host/config:/app/config \
  -v /path/to/host/onnx_export:/app/onnx_export \
  -v /path/to/host/models:/path/to/models \
  ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest

# CPU
docker run -d \
  -e API_SERVER=onnx \
  -p 8000:8000 \
  -v /path/to/host/config:/app/config \
  -v /path/to/host/onnx_export:/app/onnx_export \
  -v /path/to/host/models:/path/to/models \
  ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest-cpu
```

| Environment Variable | Default     | Description                                                                                 |
|----------------------|-------------|---------------------------------------------------------------------------------------------|
| `API_SERVER`         | `pytorch` | `pytorch` launches `api_server.py`, `onnx` launches `api_server_onnx.py`, `trt` launches `api_server_trt.py` |
| `ONNX_DEVICE`        | auto-detect | ONNX device: `cpu` or `cuda`; when unset, chosen automatically based on CUDA availability   |

> Tip: ONNX / TRT servers inside the container also listen on port 8000 (append `--port <port>` to override). Exported ONNX models are hardware-agnostic, so a single export works across both CPU and GPU images.

##### TensorRT (NVIDIA GPU only)

The GPU image already includes the TensorRT 10.16.1 runtime libraries, `trtexec`, builder resource and Python bindings (requires NVIDIA driver >= 580, supports Turing through Blackwell: sm_75/80/86/89/90/100/103/120; copied from `nvcr.io/nvidia/tensorrt:26.04-py3` at build time without keeping the full CUDA toolkit). Set `API_SERVER=trt` to start the TRT API:

```bash
docker run -d \
  --gpus all \
  -e API_SERVER=trt \
  -p 8000:8000 \
  -v /path/to/host/config:/app/config \
  -v /path/to/host/onnx_export:/app/onnx_export \
  -v /path/to/host/models:/path/to/models \
  ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest
```

Set `trt_path` for the voice in `voices.json` to the TensorRT engine directory (see "Convert to TensorRT Engines" below). TensorRT engines are tied to the GPU architecture, CUDA and TensorRT versions, so compile them on the target GPU machine.

##### Convert ONNX Models (One-off)

The image bundles the hubert / bert / sv base models and all conversion dependencies, so no host PyTorch setup is needed. Run the script interactively (prompts for image, GPT / SoVITS checkpoints, output directory, plus max_len, FP16 and accuracy validation; each option shows its purpose, choices and default):

```bash
./docker/convert_onnx.sh
```

Or pass arguments directly:

```bash
# Export FP32 ONNX
./docker/convert_onnx.sh \
  --gpt /path/to/GPT_weights_v2ProPlus/xxx.ckpt \
  --sovits /path/to/SoVITS_weights_v2ProPlus/xxx.pth \
  --output /path/to/onnx_export/my_voice

# Export and convert to FP16 (the output directory contains the FP16 models)
./docker/convert_onnx.sh \
  --gpt /path/to/GPT_weights_v2ProPlus/xxx.ckpt \
  --sovits /path/to/SoVITS_weights_v2ProPlus/xxx.pth \
  --output /path/to/onnx_export/my_voice_fp16 \
  --fp16
```

Optional flags: `--max_len` (default 1000), `--image` (default `ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest-cpu`), `--validate` (enable export accuracy validation), and `--help` for the full usage.

> Note: The script handles bind mounts (weights read-only, output ownership set to the current user). Export runs on CPU, so either image works (`--image` to switch). After conversion, mount the output directory as described in the ONNX section above and set `onnx_path` in `voices.json`.

##### Convert to TensorRT Engines (One-off, NVIDIA GPU required)

After exporting ONNX as above, compile it to TensorRT engines (the container runs with `--gpus all` and must build on the target GPU):

```bash
# Interactive: prompts for image, ONNX directory, output directory, and
# precision / shape_profile / workspace / opt_level (each with explanation and default)
./docker/convert_trt.sh

# Or pass arguments directly
./docker/convert_trt.sh \
  --input /path/to/onnx_export/my_voice_fp16 \
  --output /path/to/onnx_export/my_voice_trt
```

Optional flags: `--precision` (`auto`/`fp32`/`fp16`/`int8`/`fp8`, default `auto`; `fp32` omits `--fp16` and follows ONNX graph precision for best quality), `--shape_profile` (`auto`/`small`/`fitted`/`medium`/`large`, default `fitted`), `--workspace` (default 2048 MB), `--opt_level`, `--image` (default `ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest`; pass `gpt-sovits-gpu:latest` for a locally built image), and `--help` for the full usage.

> Note: The script mounts the ONNX directory read-only and the engine output directory read-write, and adjusts output ownership to the current user. After compilation, mount the output directory at `/app/onnx_export`, set `trt_path` in `voices.json`, and start the GPU image with `API_SERVER=trt`. TensorRT engines are tied to the GPU architecture, CUDA and TensorRT versions; recompile when hardware or environment changes.

---

### 🛠️ Build Locally

If you prefer building the image yourself:

#### 1. Prepare Assets

```bash
chmod +x prepare_assets.sh
./prepare_assets.sh
```

#### 2. Build Image

```bash
# GPU image (supports PyTorch / ONNX / TensorRT)
docker build -f docker/Dockerfile -t gpt-sovits-gpu:latest .

# CPU image
docker build -f docker/Dockerfile-cpu -t gpt-sovits-cpu:latest .
```

> Note: The GPU image is built in multiple stages on top of `python:3.11-slim-bookworm`, copying only the TensorRT 10.16.1 runtime libraries, `trtexec`, builder resource and Python bindings from `nvcr.io/nvidia/tensorrt:26.04-py3`. The NGC image is pulled once at build time as the file source (it does not end up in the final image).

---

## 🛠️ SDK

C++: [GPT-SoVITS-Devel/GPT-SoVITS-cpp](https://github.com/GPT-SoVITS-Devel/GPT-SoVITS-cpp)

---

## 🗺️ Roadmap

- [x] **V2 / V2ProPlus** full support
- [x] **TensorRT** static engine acceleration
- [x] **Zero-Copy** IOBinding optimization
- [ ] **Multi-Language Binding**:
    - [x] C++ SDK (In development)
    - [ ] Rust / Golang / Android Wrapper
- [ ] **V3 / V4** model adaptation
- [x] **Docker** one-click deployment image

---

## 🤝 Acknowledgments

Special thanks to the [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) team for providing an excellent foundation.
This project aims to push its engineering capabilities even further.

**If this project helps you, please give us a ⭐! It keeps us motivated! 🤗**