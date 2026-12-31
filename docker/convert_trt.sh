#!/usr/bin/env bash
set -euo pipefail

DEFAULT_IMAGE="ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest"
IMAGE="$DEFAULT_IMAGE"
INPUT_DIR=""
OUTPUT_DIR=""
PRECISION="auto"
SHAPE_PROFILE="fitted"
WORKSPACE=2048
OPT_LEVEL=""

usage() {
    cat <<'EOF'
Usage:
  ./docker/convert_trt.sh
      Interactive mode: prompts for image, input/output dirs, precision, shape profile, workspace and opt level.

  ./docker/convert_trt.sh --input <onnx_dir> --output <engine_dir> [options]

Convert exported ONNX models to TensorRT engines using a one-off GPU container.

Required:
  --input PATH          Directory containing exported ONNX models and config.json
  --output PATH         Output directory for compiled .engine files

Options:
  --precision MODE      auto | fp32 | fp16 | int8 | fp8 (default: auto)
  --shape_profile NAME  auto | small | fitted | medium | large (default: fitted)
  --workspace MB        Workspace size in MB (default: 2048)
  --opt_level N         TRT builder optimization level 0-5 (default: TRT default)
  --image IMAGE         Docker image to use (default: ghcr.io/stonebeta/GPT-SoVITS_minimal_inference:latest)
  -h, --help            Show this help

Note:
  TensorRT engines are tied to the GPU architecture, CUDA and TensorRT versions.
  Build them on the target GPU machine; the container is started with --gpus all.
  Build the image locally first with:
    docker build -f docker/Dockerfile -t gpt-sovits-gpu:latest .
  or use the pre-built GPU image (default).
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
    echo "=== GPT-SoVITS TensorRT 引擎编译 ==="
    echo "可选镜像："
    echo "  1) $DEFAULT_IMAGE (GPU 镜像，默认)"
    echo "  2) 自定义镜像（如本地构建的 gpt-sovits-gpu:latest）"
    read -rp "请选择镜像 [1]: " image_choice
    case "${image_choice:-1}" in
        1) IMAGE="$DEFAULT_IMAGE" ;;
        2)
            read -rp "请输入镜像名称: " IMAGE
            IMAGE="${IMAGE:-$DEFAULT_IMAGE}"
            ;;
        *) IMAGE="$image_choice" ;;
    esac

    echo ""
    echo "--- 输入输出 ---"
    echo "ONNX 模型目录：需包含导出的 8 个 .onnx 文件以及 config.json（可直接使用 convert_onnx.sh 的输出目录）"
    while true; do
        read -rp "请输入 ONNX 模型目录: " INPUT_DIR
        INPUT_DIR="$(expand_tilde "$INPUT_DIR")"
        if [[ ! -d "$INPUT_DIR" ]]; then
            echo "目录不存在: $INPUT_DIR，请重新输入。"
        elif ! compgen -G "$INPUT_DIR/*.onnx" >/dev/null; then
            echo "目录中没有 .onnx 文件: $INPUT_DIR，请重新输入。"
        else
            break
        fi
    done

    echo "TRT 引擎输出目录：保存编译生成的 8 个 .engine 文件和 config.json"
    while true; do
        read -rp "请输入 TRT 引擎输出目录: " OUTPUT_DIR
        OUTPUT_DIR="$(expand_tilde "$OUTPUT_DIR")"
        [[ -n "$OUTPUT_DIR" ]] && break
        echo "输出目录不能为空，请重新输入。"
    done

    echo ""
    echo "--- 编译选项（直接回车使用默认值） ---"

    echo ""
    echo "[precision] 精度模式"
    echo "  用途：控制 TensorRT 引擎使用的精度，影响速度、显存占用和音质。"
    echo "  可选："
    echo "    auto  （默认）自动选择：含 QDQ 量化节点的模型用 FP16+INT8，否则 FP16（推荐）"
    echo "    fp32  不启用 --fp16：按 ONNX 图精度编译（FP32 ONNX 时为纯 FP32，音质最好、速度略慢/显存略高）"
    echo "    fp16  强制使用 FP16（精度与速度平衡，推荐）"
    echo "    int8  对含 QDQ 节点的模型启用 FP16+INT8，否则 FP16（需先量化，可能影响音质）"
    echo "    fp8   FP16+FP8（需要 Ada/Hopper/Blackwell，CC >= 8.9；不支持时自动回退）"
    while true; do
        read -rp "请输入 precision [auto]: " precision_reply
        PRECISION="${precision_reply:-auto}"
        case "$PRECISION" in
            auto|fp32|fp16|int8|fp8) break ;;
            *) echo "可选值: auto | fp32 | fp16 | int8 | fp8，请重新输入。" ;;
        esac
    done

    echo ""
    echo "[shape_profile] 动态 Shape 上限配置"
    echo "  用途：限制输入动态 shape 的最大值，直接影响构建/运行时的显存占用和单段可处理长度。"
    echo "  可选："
    echo "    small   显存 <=12GB，单段约 <=6 秒"
    echo "    fitted  （默认）单段约 <=10 秒，适合 8-24GB，基于实测数据调优"
    echo "    medium  单段约 <=16 秒，适合 16-24GB"
    echo "    large   单段约 <=40 秒，适合 >=32GB"
    echo "    auto    根据检测到的 GPU 显存自动选择"
    while true; do
        read -rp "请输入 shape_profile [fitted]: " shape_reply
        SHAPE_PROFILE="${shape_reply:-fitted}"
        case "$SHAPE_PROFILE" in
            auto|small|fitted|medium|large) break ;;
            *) echo "可选值: auto | small | fitted | medium | large，请重新输入。" ;;
        esac
    done

    echo ""
    echo "[workspace] 构建时工作空间（MB）"
    echo "  用途：TensorRT 构建引擎时可用的临时显存，用于搜索/优化内核。"
    echo "  设置：默认 2048；显存充足可调大（如 4096）以加快构建或提升性能；"
    echo "        构建时显存不足（OOM）可调小（如 1024）。"
    while true; do
        read -rp "请输入 workspace (MB) [2048]: " workspace_reply
        if [[ -z "$workspace_reply" ]]; then
            WORKSPACE=2048
            break
        elif [[ "$workspace_reply" =~ ^[0-9]+$ ]] && [[ "$workspace_reply" -gt 0 ]]; then
            WORKSPACE="$workspace_reply"
            break
        else
            echo "请输入正整数（单位 MB）。"
        fi
    done

    echo ""
    echo "[opt_level] 构建优化等级（0-5）"
    echo "  用途：控制 TensorRT Builder 的优化力度。"
    echo "  设置：留空使用 TensorRT 默认（约 3）；数值越低构建越快、构建显存越少，运行时性能可能略差；"
    echo "        数值越高构建越慢，可能获得更好性能；显存紧张可设 2。"
    echo "        注意：过高的等级（如 5）更容易触发 TensorRT 优化 bug（Myelin 断言/段错误），遇到编译失败建议降到 1~2。"
    while true; do
        read -rp "请输入 opt_level (0-5，回车使用默认): " opt_reply
        if [[ -z "$opt_reply" ]]; then
            OPT_LEVEL=""
            break
        elif [[ "$opt_reply" =~ ^[0-5]$ ]]; then
            OPT_LEVEL="$opt_reply"
            break
        else
            echo "请输入 0-5 的整数，或直接回车使用默认。"
        fi
    done
else
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --input) INPUT_DIR="$2"; shift 2 ;;
            --output) OUTPUT_DIR="$2"; shift 2 ;;
            --precision) PRECISION="$2"; shift 2 ;;
            --shape_profile) SHAPE_PROFILE="$2"; shift 2 ;;
            --workspace) WORKSPACE="$2"; shift 2 ;;
            --opt_level) OPT_LEVEL="$2"; shift 2 ;;
            --image) IMAGE="$2"; shift 2 ;;
            -h|--help) usage; exit 0 ;;
            *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
        esac
    done
fi

if [[ -z "$INPUT_DIR" || -z "$OUTPUT_DIR" ]]; then
    usage >&2
    exit 1
fi
if [[ ! -d "$INPUT_DIR" ]]; then
    echo "ONNX directory not found: $INPUT_DIR" >&2
    exit 1
fi
if ! compgen -G "$INPUT_DIR/*.onnx" >/dev/null; then
    echo "No .onnx files found in: $INPUT_DIR" >&2
    exit 1
fi
if [[ ! -f "$INPUT_DIR/config.json" ]]; then
    echo "Warning: config.json not found in $INPUT_DIR (TRT runtime requires it)" >&2
fi
if ! command -v docker >/dev/null 2>&1; then
    echo "docker not found in PATH" >&2
    exit 1
fi

INPUT_DIR="$(cd "$INPUT_DIR" && pwd)"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

echo "Image:   $IMAGE"
echo "Input:   $INPUT_DIR"
echo "Output:  $OUTPUT_DIR"
echo "Options: precision=$PRECISION shape_profile=$SHAPE_PROFILE workspace=${WORKSPACE}MB opt_level=${OPT_LEVEL:-default}"

docker run --rm --gpus all \
    -v "$INPUT_DIR:/onnx:ro" \
    -v "$OUTPUT_DIR:/engines" \
    -e HOST_UID="$HOST_UID" \
    -e HOST_GID="$HOST_GID" \
    --entrypoint /bin/sh \
    "$IMAGE" -c '
set -e
trap "chown -R $HOST_UID:$HOST_GID /engines 2>/dev/null || true" EXIT
opt_level="$4"
set -- --input_dir /onnx --output_dir /engines --precision "$1" --shape_profile "$2" --workspace "$3"
if [ -n "$opt_level" ]; then
    set -- "$@" --opt_level "$opt_level"
fi
python onnx2trt.py "$@"
' _ "$PRECISION" "$SHAPE_PROFILE" "$WORKSPACE" "$OPT_LEVEL"

echo "Done. TensorRT engines saved to: $OUTPUT_DIR"
