#!/bin/zsh
set -e
SIZE=6672547088
CHUNK=1668136772
URL="https://modelscope.cn/api/v1/models/baidu/Unlimited-SVG/repo?Revision=master&FilePath=model-00001-of-000001.safetensors"
for i in 0 1 2 3; do
  s=$((i*CHUNK)); e=$((s+CHUNK-1)); [ $e -ge $SIZE ] && e=$((SIZE-1))
  ( for attempt in 1 2 3 4 5; do
      curl -sL --retry 3 --retry-delay 2 -r ${s}-${e} "$URL" -o model/part${i} && \
      [ $(stat -f%z model/part${i}) -eq $((e-s+1)) ] && break
      echo "retry part $i attempt $attempt" >&2; sleep 2
    done ) &
done
wait
cat model/part0 model/part1 model/part2 model/part3 > model/model-00001-of-000001.safetensors
shasum -a 256 model/model-00001-of-000001.safetensors
ls -l model/
