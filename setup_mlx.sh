#!/bin/bash
# Unlimited-SVG MLX backend (Apple Silicon) + FastAPI service
set -euo pipefail
cd "$(dirname "$0")"

command -v uv >/dev/null || { echo "缺少 uv，请先安装：https://docs.astral.sh/uv/"; exit 1; }
[ -f model/model-00001-of-000001.safetensors ] || {
  echo "未找到模型权重，请先运行 ./setup.sh"; exit 1;
}

echo "==> 1/4 创建 MLX 环境"
[ -d .venv-mlx ] || uv venv .venv-mlx --python 3.12
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
uv pip install --python .venv-mlx/bin/python \
  "mlx==0.26.3" "mlx-lm==0.23.0" "transformers==4.57.0" \
  sentencepiece soundfile

echo "==> 2/4 安装 mlx-vlm 0.3.5 并打补丁"
uv pip install --python .venv-mlx/bin/python pip
.venv-mlx/bin/python -m pip install --no-deps "mlx-vlm==0.3.5"
.venv-mlx/bin/python mlx_patch.py

echo "==> 3/4 安装服务与评测依赖"
uv pip install --python .venv-mlx/bin/python -r requirements-serve.txt
uv pip install --python .venv-mlx/bin/python -r requirements-bench.txt

echo "==> 4/4 检查"
.venv-mlx/bin/python - <<'PY'
import mlx.core as mx
import mlx_engine
print("mlx", mx.__version__ if hasattr(mx, "__version__") else "ok")
print("patched", mlx_engine.verify_patches()[0])
PY
echo
echo "完成："
echo "  .venv-mlx/bin/python run.py --image testdata/shapes_text.png --out outputs/mlx --backend mlx"
echo "  .venv-mlx/bin/python serve.py --backend mlx --port 8001"
