#!/usr/bin/env bash
set -euo pipefail

DEFAULT_IMAGE="ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest-cpu"
IMAGE="$DEFAULT_IMAGE"
MAX_LEN=1000
USE_FP16=0
VALIDATE=0
GPT_PATH=""
SOVITS_PATH=""
OUTPUT_DIR=""

usage() {
    cat <<'EOF'
Usage:
  ./docker/convert_onnx.sh
      Interactive mode: prompts for image, paths, output dir, max_len, FP16 and validation.

  ./docker/convert_onnx.sh --gpt <gpt.ckpt> --sovits <sovits.pth> --output <dir> [options]

Convert GPT/SoVITS checkpoints to ONNX using a one-off Docker container.

Required:
  --gpt PATH       Path to the GPT checkpoint (.ckpt)
  --sovits PATH    Path to the SoVITS checkpoint (.pth)
  --output PATH    Output directory for the exported ONNX models

Options:
  --fp16           Convert exported models to FP16 (final output is FP16)
  --max_len N      Pre-allocated KV cache length (default: 1000)
  --image IMAGE    Docker image to use (default: ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest-cpu)
  --validate       Enable ONNX export accuracy validation
  -h, --help       Show this help
EOF
}

expand_tilde() {
    case "$1" in
        "~") printf '%s\n' "$HOME" ;;
        "~/"*) printf '%s\n' "${HOME}/${1#\~/}" ;;
        *) printf '%s\n' "$1" ;;
    esac
}

if [[ $# -eq 0 ]]; then
    echo "=== GPT-SoVITS ONNX 转换 ==="
    echo "可选镜像："
    echo "  1) $DEFAULT_IMAGE (CPU 镜像，默认)"
    echo "  2) ${DEFAULT_IMAGE%-cpu} (GPU 镜像)"
    echo "  3) 自定义镜像"
    read -rp "请选择镜像 [1]: " image_choice
    case "${image_choice:-1}" in
        1) IMAGE="$DEFAULT_IMAGE" ;;
        2) IMAGE="${DEFAULT_IMAGE%-cpu}" ;;
        3)
            read -rp "请输入镜像名称: " IMAGE
            IMAGE="${IMAGE:-$DEFAULT_IMAGE}"
            ;;
        *) IMAGE="$image_choice" ;;
    esac

    echo ""
    echo "--- 输入输出 ---"
    echo "GPT 权重：训练好的 GPT 模型文件（.ckpt）"
    while true; do
        read -rp "请输入 GPT 权重路径 (.ckpt): " GPT_PATH
        GPT_PATH="$(expand_tilde "$GPT_PATH")"
        [[ -f "$GPT_PATH" ]] && break
        echo "文件不存在: $GPT_PATH，请重新输入。"
    done

    echo "SoVITS 权重：训练好的 SoVITS 模型文件（.pth）"
    while true; do
        read -rp "请输入 SoVITS 权重路径 (.pth): " SOVITS_PATH
        SOVITS_PATH="$(expand_tilde "$SOVITS_PATH")"
        [[ -f "$SOVITS_PATH" ]] && break
        echo "文件不存在: $SOVITS_PATH，请重新输入。"
    done

    echo "输出目录：保存导出的 8 个 .onnx 和 config.json（开启 FP16 时最终为该目录下的 FP16 模型）"
    while true; do
        read -rp "请输入输出目录: " OUTPUT_DIR
        OUTPUT_DIR="$(expand_tilde "$OUTPUT_DIR")"
        [[ -n "$OUTPUT_DIR" ]] && break
        echo "输出目录不能为空，请重新输入。"
    done

    echo ""
    echo "--- 导出选项（直接回车使用默认值） ---"

    echo ""
    echo "[max_len] 预分配 KV Cache 最大长度"
    echo "  用途：导出时给 GPT 模型预分配的 KV cache 长度（gpt_step 的静态维度），决定单次推理可容纳的最大 token 数。"
    echo "  设置：常用 1000；需要一次处理更长文本/参考音频时可调大（如 1500~2000），但更占显存；"
    echo "        显存紧张或短句为主可调小（如 500~800）。"
    while true; do
        read -rp "请输入 max_len [1000]: " max_len_reply
        if [[ -z "$max_len_reply" ]]; then
            MAX_LEN=1000
            break
        elif [[ "$max_len_reply" =~ ^[0-9]+$ ]] && [[ "$max_len_reply" -gt 0 ]]; then
            MAX_LEN="$max_len_reply"
            break
        else
            echo "请输入正整数。"
        fi
    done

    echo ""
    echo "[fp16] 是否转换为 FP16 混合精度"
    echo "  用途：导出后再用 onnx_to_fp16.py 转成 FP16 混合精度，模型更小、推理更快、显存占用更低。"
    echo "  设置：默认 N（保持 FP32）；输入 y 开启。vq_encoder / sv_embedding / spectrogram 会自动保持 FP32。"
    while true; do
        read -rp "是否转换为 FP16? [y/N]: " fp16_reply
        case "${fp16_reply:-N}" in
            y|Y|yes|YES) USE_FP16=1; break ;;
            n|N|no|NO) USE_FP16=0; break ;;
            *) echo "请输入 y 或 n（回车默认 N）。" ;;
        esac
    done

    echo ""
    echo "[validate] 是否启用导出精度校验"
    echo "  用途：导出时逐模型对比 PyTorch 与 ONNX 输出并生成校验报告，便于排查精度问题。"
    echo "  设置：默认 N（更快）；需要排查精度损失时输入 y（导出耗时明显增加）。"
    while true; do
        read -rp "是否启用导出精度校验? [y/N]: " validate_reply
        case "${validate_reply:-N}" in
            y|Y|yes|YES) VALIDATE=1; break ;;
            n|N|no|NO) VALIDATE=0; break ;;
            *) echo "请输入 y 或 n（回车默认 N）。" ;;
        esac
    done
else
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --gpt) GPT_PATH="$2"; shift 2 ;;
            --sovits) SOVITS_PATH="$2"; shift 2 ;;
            --output) OUTPUT_DIR="$2"; shift 2 ;;
            --fp16) USE_FP16=1; shift ;;
            --max_len) MAX_LEN="$2"; shift 2 ;;
            --image) IMAGE="$2"; shift 2 ;;
            --validate) VALIDATE=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
        esac
    done
fi

if [[ -z "$GPT_PATH" || -z "$SOVITS_PATH" || -z "$OUTPUT_DIR" ]]; then
    usage >&2
    exit 1
fi
if [[ ! -f "$GPT_PATH" ]]; then
    echo "GPT checkpoint not found: $GPT_PATH" >&2
    exit 1
fi
if [[ ! -f "$SOVITS_PATH" ]]; then
    echo "SoVITS checkpoint not found: $SOVITS_PATH" >&2
    exit 1
fi
if ! command -v docker >/dev/null 2>&1; then
    echo "docker not found in PATH" >&2
    exit 1
fi

GPT_PATH="$(cd "$(dirname "$GPT_PATH")" && pwd)/$(basename "$GPT_PATH")"
SOVITS_PATH="$(cd "$(dirname "$SOVITS_PATH")" && pwd)/$(basename "$SOVITS_PATH")"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

if [[ "$USE_FP16" -eq 1 ]]; then
    WORK_DIR="$(mktemp -d)"
    trap 'rm -rf "$WORK_DIR"' EXIT
    EXTRA_MOUNTS=(-v "$WORK_DIR:/work")
    EXPORT_DIR="/work"
else
    EXTRA_MOUNTS=()
    EXPORT_DIR="/output"
fi

VALIDATE_FLAG=""
if [[ "$VALIDATE" -eq 1 ]]; then
    VALIDATE_FLAG="--validate"
fi

echo "Image:    $IMAGE"
echo "GPT:      $GPT_PATH"
echo "SoVITS:   $SOVITS_PATH"
echo "Output:   $OUTPUT_DIR"
echo "MaxLen:   $MAX_LEN"
echo "FP16:     $([[ "$USE_FP16" -eq 1 ]] && echo enabled || echo disabled)"
echo "Validate: $([[ "$VALIDATE" -eq 1 ]] && echo enabled || echo disabled)"

docker run --rm \
    -v "$GPT_PATH:/input/gpt.ckpt:ro" \
    -v "$SOVITS_PATH:/input/sovits.pth:ro" \
    -v "$OUTPUT_DIR:/output" \
    "${EXTRA_MOUNTS[@]}" \
    -e HOST_UID="$HOST_UID" \
    -e HOST_GID="$HOST_GID" \
    --entrypoint /bin/sh \
    "$IMAGE" -c '
set -e
trap "chown -R $HOST_UID:$HOST_GID /output 2>/dev/null || true" EXIT
export_dir="$1"
python export_onnx.py \
    --gpt_path /input/gpt.ckpt \
    --sovits_path /input/sovits.pth \
    --output_dir "$export_dir" \
    --max_len "$2" \
    ${4:+"$4"}
if [ "$3" = "1" ]; then
    python onnx_to_fp16.py --input_dir "$export_dir" --output_dir /output
fi
' _ "$EXPORT_DIR" "$MAX_LEN" "$USE_FP16" "$VALIDATE_FLAG"

echo "Done. ONNX models saved to: $OUTPUT_DIR"
