#!/usr/bin/env bash
# Gera as predições por imagem (results/preds/*.npz) das variantes da borda, 5 sementes, para o bootstrap.
# Feito para rodar com o PC em uso: prioridade mínima de CPU e disco, 2 núcleos e teto de 8 GB de RAM.
# Uso: nohup bash scripts/rodar_preds.sh > logs/preds.log 2>&1 &
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
LEVE="systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 nice -n 19 ionice -c3 taskset -c 6,7"
mkdir -p results/preds
for k in 0 1 2 3 4; do
  P=$([ $k = 0 ] || echo s${k}_)
  for spec in "yolo26n_640_fp32.onnx 640 n640_fp32" "yolo26n_640_int8.onnx 640 n640_int8_minmax" \
              "yolo26n_640_int8_pct_c0.onnx 640 n640_int8_pct_c0" "yolo26n_640_int8_ncnn_model 640 n640_ncnn_int8" \
              "yolo26n_poda30_640_fp32.onnx 640 poda30_fp32" "yolo26n_poda30_640_int8_ncnn_model 640 poda30_ncnn_int8" \
              "yolo26n_treino416_416_fp32.onnx 416 n416_fp32" "yolo26n_treino416_416_int8_ncnn_model 416 n416_ncnn_int8" \
              "yolo26n_treino320_320_fp32.onnx 320 n320_fp32" "yolo26n_treino320_320_int8_ncnn_model 320 n320_ncnn_int8" \
              "yolo26n1024_1024_fp32.onnx 1024 n1024_fp32" "yolo26m_640_fp32.onnx 640 m640_fp32"; do
    set -- $spec
    f=models/$P$1; o=results/preds/${3}_s$k.npz
    [ -e $f ] || { echo "sem $f"; continue; }
    [ -f $o ] && continue
    $LEVE .venv/bin/python scripts/evaluate.py --weights $f --data configs/sard.yaml --imgsz $2 --device cpu \
        --out results/avaliacao_preds.csv --save-preds $o --obs "seed=$k|$3"
  done
done
echo "=== predições concluídas: $(date) ==="
