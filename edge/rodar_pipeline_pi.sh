#!/usr/bin/env bash
# Na Orange Pi (dentro de edge_pacote/): FPS ponta a ponta em série × pipeline em paralelo.
# Saída: resultados/pipeline.csv (copie para results/pipeline_orangepi.csv no PC).
set -u
cd "$(dirname "$0")"
PY=${PY:-~/sar-venv/bin/python}
N=${N:-100}; REPS=${REPS:-3}
for spec in "modelos/yolo26n_640_int8.onnx onnx" "modelos/yolo26n_640_int8_ncnn_model ncnn" ${EXTRA:-}; do
  set -- $spec
  $PY pipeline.py --model $1 --backend $2 --modo serie    --infer-threads 4 --n $N --reps $REPS
  $PY pipeline.py --model $1 --backend $2 --modo pipeline --infer-threads 3 --n $N --reps $REPS
  $PY pipeline.py --model $1 --backend $2 --modo pipeline --infer-threads 4 --n $N --reps $REPS
done
echo "fim: $(date -Iseconds)"
