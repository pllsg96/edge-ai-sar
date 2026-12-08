#!/usr/bin/env bash
# Velocidade/RAM/CPU de todas as variantes ONNX na CPU do desktop (referência) + RTX 4060 com energia.
# Rode com a máquina OCIOSA (sem treino, navegador pesado etc.). REPS repetições de cada medida.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
REPS=${REPS:-3}
CPU=$(lscpu | grep "Model name" | sed 's/.*: *//')

for f in models/*_fp32.onnx models/*_int8.onnx; do
  s=$(basename $f .onnx | grep -oE '_(1024|640|416|320)_' | tr -d _)
  for r in $(seq $REPS); do
    $PY scripts/bench.py --model $f --imgsz $s --threads 4 --n 100 --idle 2 \
        --out results/bench_desktop_cpu.csv --obs "$CPU, 4 threads, rep $r"
  done
done

# RTX 4060 (PyTorch), com energia via NVML
for spec in "runs/train/yolo26n_sard_640/weights/best.pt 640" \
            "runs/train/yolo26n_sard_1024/weights/best.pt 1024" \
            "runs/prune/yolo26n_sard_640_poda30_ft/weights/best.pt 640" \
            "runs/train/yolo26m_sard_640/weights/best.pt 640"; do
  set -- $spec
  for half in "" "--half"; do
    for r in $(seq $REPS); do
      $PY scripts/bench_gpu.py --weights $1 --imgsz $2 $half --obs "rep $r"
    done
  done
done
echo "=== benchmarks concluídos: $(date) ==="
