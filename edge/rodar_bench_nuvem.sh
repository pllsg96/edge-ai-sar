#!/usr/bin/env bash
# No Orange Pi: mede o ponta a ponta contra o Space ZeroGPU do Hugging Face.
# Uso: [HF_TOKEN=<token>] bash rodar_bench_nuvem.sh https://<usuario>-<space>.hf.space "cabo"
# CPU do Space: N=100 por repetição. GPU (ZeroGPU tem cota diária): N_GPU=30 por repetição.
set -e
cd "$(dirname "$0")"
URL=$1; OBS=${2:-}
PY=${PY:-~/sar-venv/bin/python}
mkdir -p resultados
for MOD in ${MODELOS:-m640 n640}; do
  for r in 1 2 3; do
    $PY client_bench_gradio.py --url "$URL" --images imagens --modelo $MOD --device cpu --n ${N:-100} --obs "$OBS rep $r"
  done
done
for MOD in ${MODELOS_GPU:-m640}; do
  for r in 1 2 3; do
    $PY client_bench_gradio.py --url "$URL" --images imagens --modelo $MOD --device gpu --n ${N_GPU:-30} --obs "$OBS rep $r"
  done
done
