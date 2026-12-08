#!/usr/bin/env bash
# Repetição com outras sementes (a semente 0 já existe) para medir a variação do próprio treino.
# Modelos n (centrais e baratos): sementes 1–4 → 5 treinos. Modelo m (82 min cada): sementes 1–2 → 3 treinos.
# Para cada semente: treina n@640, n@416, n@320, n@1024, m@640 e a poda 30% (a partir do n@640 da
# mesma semente); gera as mesmas variantes (ONNX FP32/INT8, NCNN FP32/INT8) e avalia TODAS as
# sementes (0, 1, 2) só no teste do SARD (HERIDAL fora, D17) com o mesmo evaluate.py em results/avaliacao_seeds.csv.
# Resumo (média ± desvio): .venv/bin/python scripts/resumo_seeds.py
# Velocidade NÃO é repetida: latência não depende da semente (mesma arquitetura).
# Modelos das sementes 1/2 ficam em models/s{k}_... (fora do pacote da Orange Pi).
# Uso: nohup bash scripts/rodar_seeds.sh > logs/seeds.log 2>&1 &
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SEEDS=${SEEDS:-"1 2 3 4"}   # sementes extras dos modelos n
SEEDS_M=${SEEDS_M:-"1 2"}   # sementes extras do m
tem_m () { [ $1 = 0 ] || [[ " $SEEDS_M " == *" $1 "* ]]; }
OUT=results/avaliacao_seeds.csv

bash scripts/vigia_gpu.sh &   # vigia de temperatura (para tudo se a GPU ficar >= 80 °C)

treina () {  # rótulo comando...
  local log=logs/seeds_$1.log; shift
  echo "=== início $(basename $log): $(date) ==="
  "$@" > $log 2>&1
  echo "=== fim $(basename $log): $(date) (código $?) ==="
}

# ---------------- 1) treinos (GPU)
for k in $SEEDS; do
  for s in 640 416 320 1024; do
    [ -f runs/train/yolo26n_sard_${s}_s$k/weights/best.pt ] || \
      treina n${s}_s$k $PY scripts/train.py --model n --imgsz $s --batch 16 --seed $k
  done
  tem_m $k && [ ! -f runs/train/yolo26m_sard_640_s$k/weights/best.pt ] && \
    treina m640_s$k $PY scripts/train.py --model m --imgsz 640 --seed $k
  [ -f runs/prune/yolo26n_sard_640_s${k}_poda30_ft/weights/best.pt ] || \
    treina poda30_s$k $PY scripts/prune.py --weights runs/train/yolo26n_sard_640_s$k/weights/best.pt \
      --ratio 0.3 --epochs 50 --seed $k
done

# ---------------- 2) variantes (mesmos nomes da semente 0, com prefixo s{k}_)
for k in $SEEDS; do
  P=s${k}_
  $PY scripts/make_variants.py --weights runs/train/yolo26n_sard_640_s$k/weights/best.pt --name ${P}yolo26n --imgsz 640 416 320
  $PY scripts/make_variants.py --weights runs/train/yolo26n_sard_416_s$k/weights/best.pt --name ${P}yolo26n_treino416 --imgsz 416
  $PY scripts/make_variants.py --weights runs/train/yolo26n_sard_320_s$k/weights/best.pt --name ${P}yolo26n_treino320 --imgsz 320
  $PY scripts/make_variants.py --weights runs/train/yolo26n_sard_1024_s$k/weights/best.pt --name ${P}yolo26n1024 --imgsz 1024 --no-ncnn
  tem_m $k && $PY scripts/make_variants.py --weights runs/train/yolo26m_sard_640_s$k/weights/best.pt --name ${P}yolo26m --imgsz 640 --no-ncnn
  $PY scripts/make_variants.py --weights runs/prune/yolo26n_sard_640_s${k}_poda30_ft/weights/best.pt --name ${P}yolo26n_poda30 --imgsz 640
  for o in yolo26n_640 yolo26n_treino416_416 yolo26n_treino320_320 yolo26n_poda30_640; do
    $PY scripts/make_ncnn_int8.py --only ${P}$o
  done
done

# ---------------- 3) avaliação de todas as sementes (teste do SARD), CPU, mesmo avaliador
avalia () {  # semente arquivo imgsz rótulo
  for ds in sard; do   # HERIDAL fora (D17)
    $PY scripts/evaluate.py --weights $2 --data configs/$ds.yaml --imgsz $3 --device cpu \
        --out $OUT --obs "seed=$1|$4"
  done
}
for k in 0 $SEEDS; do
  P=$([ $k = 0 ] || echo s${k}_)
  M=models/$P
  avalia $k ${M}yolo26n_640_fp32.onnx 640 "n640 fp32"
  avalia $k ${M}yolo26n_640_int8.onnx 640 "n640 int8 onnx"
  avalia $k ${M}yolo26n_640_ncnn_model 640 "n640 ncnn fp32"
  avalia $k ${M}yolo26n_640_int8_ncnn_model 640 "n640 ncnn int8"
  avalia $k ${M}yolo26n_416_fp32.onnx 416 "n640 avaliado em 416"
  avalia $k ${M}yolo26n_320_fp32.onnx 320 "n640 avaliado em 320"
  avalia $k ${M}yolo26n_treino416_416_fp32.onnx 416 "n416 nativo fp32"
  avalia $k ${M}yolo26n_treino416_416_int8_ncnn_model 416 "n416 nativo ncnn int8"
  avalia $k ${M}yolo26n_treino320_320_fp32.onnx 320 "n320 nativo fp32"
  avalia $k ${M}yolo26n_treino320_320_int8_ncnn_model 320 "n320 nativo ncnn int8"
  avalia $k ${M}yolo26n1024_1024_fp32.onnx 1024 "n1024 fp32"
  avalia $k ${M}yolo26n1024_1024_int8.onnx 1024 "n1024 int8 onnx"
  avalia $k ${M}yolo26n_poda30_640_fp32.onnx 640 "poda30 fp32"
  avalia $k ${M}yolo26n_poda30_640_int8_ncnn_model 640 "poda30 ncnn int8"
  if tem_m $k; then
    avalia $k ${M}yolo26m_640_fp32.onnx 640 "m640 fp32"
    avalia $k ${M}yolo26m_640_int8.onnx 640 "m640 int8 onnx"
  fi
done
$PY scripts/resumo_seeds.py
echo "=== sementes concluídas: $(date) ==="
