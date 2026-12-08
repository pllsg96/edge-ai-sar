#!/usr/bin/env bash
# Calibrações do INT8 do ONNX Runtime no n640 (augmentation padrão), sementes 0–4, avaliadas no teste do SARD.
# A referência (MinMax, primeira conv INT8) já está em results/avaliacao_seeds.csv ("n640 int8 onnx").
# Saída: results/avaliacao_calib.csv (obs = "calib=TAG|seed=K"). Uso: nohup bash scripts/rodar_calib.sh > logs/calib.log 2>&1 &
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CAP="systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0"   # trava de memória: nunca mais congelar o PC
for k in ${SEEDS:-0 1 2 3 4}; do
  P=$([ $k = 0 ] || echo s${k}_)
  F=models/${P}yolo26n_640_fp32.onnx
  for spec in "Percentile|" "Entropy|" "MinMax|--first-fp32" "Percentile|--first-fp32"; do
    m=${spec%%|*}; opt=${spec#*|}
    tag=$(case $m in MinMax) echo minmax;; Percentile) echo pct;; Entropy) echo ent;; esac)$([ -n "$opt" ] && echo _c0)
    out=models/${P}yolo26n_640_int8_${tag}.onnx
    [ -f $out ] || $CAP $PY scripts/calib_int8.py --fp32 $F --method $m $opt || { echo "FALHOU $out"; continue; }
    $CAP $PY scripts/evaluate.py --weights $out --data configs/sard.yaml --imgsz 640 --device cpu \
        --out results/avaliacao_calib.csv --obs "calib=$tag|seed=$k"
  done
  echo "=== semente $k concluída: $(date) ==="
done
echo "=== calibração concluída: $(date) ==="
