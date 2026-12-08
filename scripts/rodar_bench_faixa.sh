#!/usr/bin/env bash
# Refaz o benchmark do PC gravando o tempo de CADA imagem/inferência (faixa p5–p95 e desvio entre imagens).
# Rode com a máquina OCIOSA e a GPU livre (antes das sementes).
#  CPU (Ryzen, ONNX Runtime, 4 threads): todas as variantes de models/ -> results/bench_desktop_cpu_faixa.csv
#                                         + results/tempos_desktop_cpu.csv
#  GPU (RTX 4060): PyTorch FP32/FP16 e TensorRT FP32/FP16 -> results/bench_gpu_faixa.csv + results/tempos_gpu.csv
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
REPS=${REPS:-3}
CPU=$(lscpu | grep "Model name" | sed 's/.*: *//')
echo "=== início: $(date) ==="
for f in models/yolo26*_fp32.onnx models/yolo26*_int8.onnx; do
  s=$(basename $f .onnx | grep -oE '_(1024|640|416|320)_' | tr -d _)
  for r in $(seq $REPS); do
    $PY scripts/bench.py --model $f --imgsz $s --threads 4 --n 100 --idle 2 \
        --out results/bench_desktop_cpu_faixa.csv --tempos results/tempos_desktop_cpu.csv \
        --obs "$CPU, 4 threads, rep $r"
  done
done
echo "=== CPU concluída: $(date) ==="
for spec in "runs/train/yolo26n_sard_640/weights/best.pt yolo26n_640 640" \
            "runs/train/yolo26n_sard_1024/weights/best.pt yolo26n1024_1024 1024" \
            "runs/prune/yolo26n_sard_640_poda30_ft/weights/best.pt yolo26n_poda30_640 640" \
            "runs/train/yolo26m_sard_640/weights/best.pt yolo26m_640 640"; do
  set -- $spec
  for r in $(seq $REPS); do
    for w in "$1" "$1 --half" "models/$2_fp32.engine" "models/$2_fp16.engine"; do
      $PY scripts/bench_gpu.py --weights $w --imgsz $3 --out results/bench_gpu_faixa.csv \
          --tempos results/tempos_gpu.csv --obs "rep $r"
    done
  done
done
echo "=== bench com faixa concluído: $(date) ==="
