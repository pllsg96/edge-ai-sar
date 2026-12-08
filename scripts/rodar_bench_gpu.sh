#!/usr/bin/env bash
# RTX 4060: PyTorch (FP32/FP16) × TensorRT (FP32/FP16), com energia (NVML). REPS repetições.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
REPS=${REPS:-3}
for spec in "runs/train/yolo26n_sard_640/weights/best.pt yolo26n_640 640" \
            "runs/train/yolo26n_sard_1024/weights/best.pt yolo26n1024_1024 1024" \
            "runs/prune/yolo26n_sard_640_poda30_ft/weights/best.pt yolo26n_poda30_640 640" \
            "runs/train/yolo26m_sard_640/weights/best.pt yolo26m_640 640"; do
  set -- $spec
  for r in $(seq $REPS); do
    $PY scripts/bench_gpu.py --weights $1 --imgsz $3 --obs "rep $r"
    $PY scripts/bench_gpu.py --weights $1 --imgsz $3 --half --obs "rep $r"
    $PY scripts/bench_gpu.py --weights models/$2_fp32.engine --imgsz $3 --obs "rep $r"
    $PY scripts/bench_gpu.py --weights models/$2_fp16.engine --imgsz $3 --obs "rep $r"
  done
done
echo "=== bench GPU concluído: $(date) ==="
