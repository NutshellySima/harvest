# Shared settings, sourced by every script. Override any of these in the environment before running.
: "${KIT_DIR:=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
: "${VENV:=$KIT_DIR/.venv}"                      # Python environment made by h100/setup.sh
: "${KIT_TRT_CACHE:=$KIT_DIR/trt-cache}"         # TensorRT engines, built on first use
export KIT_DIR VENV KIT_TRT_CACHE
