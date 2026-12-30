#!/bin/sh
set -e

# onnxruntime-gpu dlopens CUDA/cuDNN libraries; expose the copies bundled by torch inside the venv
NVIDIA_LIB_DIRS=$(find /venv/lib/python*/site-packages/nvidia \
    /usr/local/lib/python*/dist-packages/nvidia \
    /usr/local/lib/python*/site-packages/nvidia \
    -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd ':' -)
if [ -n "$NVIDIA_LIB_DIRS" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

API_SERVER="${API_SERVER:-pytorch}"

has_arg() {
    option=$1
    shift
    for arg in "$@"; do
        case "$arg" in
            "$option"|"$option"=*) return 0 ;;
        esac
    done
    return 1
}

case "$API_SERVER" in
    pytorch|torch)
        server="api_server.py"
        ;;
    onnx)
        server="api_server_onnx.py"
        if ! has_arg --port "$@"; then
            set -- "$@" --port 8000
        fi
        if ! has_arg --device "$@"; then
            device="${ONNX_DEVICE:-}"
            if [ -z "$device" ]; then
                device=$(python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")' 2>/dev/null || true)
                [ -n "$device" ] || device=cpu
            fi
            set -- "$@" --device "$device"
        fi
        ;;
    trt)
        server="api_server_trt.py"
        if ! has_arg --port "$@"; then
            set -- "$@" --port 8000
        fi
        ;;
    *)
        echo "Unsupported API_SERVER: ${API_SERVER} (expected: pytorch | onnx | trt)" >&2
        exit 1
        ;;
esac

exec python "$server" "$@"
