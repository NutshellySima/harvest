#!/usr/bin/env bash
# One-time setup on a Linux x86-64 machine with an H100 (EC2 Deep Learning Base AMI, or any machine you already have). No weights are
# downloaded: the drafters and hosts run with random weights and the real shapes. Everything goes into ./.venv.
#   driver >= 580: CUDA 13.0 builds, the versions used on our A100 machines.   driver 525-579: the same torch / TensorRT versions, CUDA 12 builds.
# STATUS: neither branch has been run on an H100 yet; the CUDA 12 branch has only been checked for "all packages exist".
#   bash h100/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); echo "driver $drv, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $(nproc) vCPU"
if [ "${drv%%.*}" -ge 580 ]; then CU=cu130; TRT=cu13; elif [ "${drv%%.*}" -ge 525 ]; then CU=cu126; TRT=cu12
else echo "driver $drv is older than 525, not supported"; exit 1; fi
echo "using torch $CU, tensorrt-$TRT"
command -v nvidia-cuda-mps-control >/dev/null || { echo "no nvidia-cuda-mps-control"; exit 1; }
command -v gcc >/dev/null || { echo "gcc is missing; install it first (Ubuntu: sudo apt-get install -y gcc)"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x .venv/bin/python ] || uv venv --python 3.11 .venv
P="uv pip install --python .venv/bin/python"
$P --index-url https://download.pytorch.org/whl/$CU torch==2.14.1 torchvision==0.29.1
$P numpy==2.3.5 transformers==5.19.0 aiohttp
$P --no-deps --extra-index-url https://pypi.nvidia.com tensorrt-$TRT==11.5.0.63 tensorrt-$TRT-bindings==11.5.0.63 tensorrt-$TRT-libs==11.5.0.63
$P onnx==1.23.2 onnx-ir==1.1.0 onnxscript==0.7.2
bash shim/build.sh
.venv/bin/python -c "
import torch, tensorrt, onnx
p = torch.cuda.get_device_properties(0); print('torch', torch.__version__, 'trt', tensorrt.__version__, p.name, p.multi_processor_count, 'SMs')"
lscpu -e=CPU,CORE | head -20
