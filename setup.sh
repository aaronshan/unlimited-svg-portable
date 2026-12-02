#!/bin/bash
# Unlimited-SVG 本地部署（macOS Apple Silicon / MPS）
# 在仓库根目录执行：./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

SIZE=6672547088
SHA=50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc
BASE="https://modelscope.cn/api/v1/models/baidu/Unlimited-SVG/repo?Revision=master&FilePath="
FILES="config.json configuration.json configuration_deepseek_v2.py conversation.py deepencoder.py modeling_deepseekv2.py modeling_unlimitedsvg.py processor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json model.safetensors.index.json"

command -v uv >/dev/null || { echo "缺少 uv，请先安装：https://docs.astral.sh/uv/"; exit 1; }
[ "$(uname -m)" = "arm64" ] || echo "提示：脚本按 Apple Silicon 编写，当前架构 $(uname -m)"

mkdir -p model model_code

echo "==> 1/5 下载模型定义文件"
for f in $FILES; do
  if [ ! -s "model_code/$f" ]; then
    curl -fsSL --retry 3 "$BASE$f" -o "model_code/$f"
  fi
done

echo "==> 2/5 下载权重（4 分片并行，约 6.7GB）"
if [ ! -f model/model-00001-of-000001.safetensors ]; then
  CHUNK=$(( (SIZE + 3) / 4 ))
  for i in 0 1 2 3; do
    s=$((i * CHUNK)); e=$((s + CHUNK - 1)); [ $e -ge $SIZE ] && e=$((SIZE - 1))
    (
      expected=$((e - s + 1))
      for attempt in 1 2 3 4 5; do
        curl -fsSL --retry 3 -r "${s}-${e}" "$BASE/model-00001-of-000001.safetensors" -o "model/part${i}" || true
        got=$(stat -f%z "model/part${i}" 2>/dev/null || echo 0)
        if [ "$got" -eq "$expected" ]; then break; fi
        echo "  part $i 重试 ($attempt, $got/$expected)" >&2
      done
      got=$(stat -f%z "model/part${i}" 2>/dev/null || echo 0)
      [ "$got" -eq "$expected" ] || { echo "part $i 下载失败" >&2; exit 1; }
    ) &
  done
  wait
  cat model/part0 model/part1 model/part2 model/part3 > model/model-00001-of-000001.safetensors
  rm -f model/part0 model/part1 model/part2 model/part3
fi

echo "==> 3/5 校验权重"
echo "$SHA  model/model-00001-of-000001.safetensors" | shasum -a 256 -c

echo "==> 4/5 创建虚拟环境并安装依赖"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
[ -d .venv ] || uv venv .venv --python 3.12
uv pip install --python .venv/bin/python \
  torch torchvision transformers==4.46.3 tokenizers==0.20.3 safetensors \
  pillow einops addict easydict accelerate requests "huggingface_hub<0.37"

echo "==> 5/5 应用 MPS 补丁"
.venv/bin/python patch_model.py

echo
echo "部署完成。试跑："
echo "  .venv/bin/python run_mps.py --image testdata/shapes_text.png --out outputs/demo"
