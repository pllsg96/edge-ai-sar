#!/usr/bin/env bash
# Experimento de data augmentation no n640 (foco: a borda).
# Três configurações com as mesmas sementes 0–4 e a mesma divisão do SARD:
#   (a) nenhum  — augmentation desligada         -> runs/train/yolo26n_sard_640_augnenhum[_sK]
#   (b) padrao  — a do Ultralytics (já existe: os n640 das sementes, nada a treinar)
#   (c) aereo   — rotação livre, flip vertical, escala e brilho mais fortes -> ..._augaereo[_sK]
# Para (a) e (c): treina, gera ONNX FP32/INT8 e NCNN INT8 (mesmo pipeline das sementes) e avalia
# no teste do SARD na CPU. A pergunta é se o ganho de recall sobrevive ao INT8.
# Saída: results/avaliacao_aug.csv (obs = "aug=X|seed=K|config"); a (b) vem de results/avaliacao_seeds.csv.
# Medida na Orange Pi: depois, manualmente (latência deve ser a mesma, o modelo não muda).
# Uso: nohup bash scripts/rodar_aug.sh > logs/aug.log 2>&1 &
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SEEDS=${SEEDS:-"0 1 2 3 4"}
AUGS=${AUGS:-"aereo nenhum"}
OUT=results/avaliacao_aug.csv

bash scripts/vigia_gpu.sh &   # para tudo se a GPU passar de 80 °C

run () { [ $1 = 0 ] && echo "" || echo "_s$1"; }   # sufixo da semente no nome do run
pre () { [ $1 = 0 ] && echo "" || echo "s$1_"; }   # prefixo da semente no nome do modelo

# 1) treinos (intercalados por semente: se parar no meio, as duas configs têm as mesmas sementes)
for k in $SEEDS; do
  for a in $AUGS; do
    R=runs/train/yolo26n_sard_640_aug${a}$(run $k)
    if [ -f $R/weights/last.pt ] && [ ! -f $R/.concluido ]; then
      echo "AVISO: $R incompleto de uma execução anterior; movendo para runs/incompletos/"
      mkdir -p runs/incompletos && mv $R runs/incompletos/$(basename $R)_$(date +%s)
    fi
    [ -f $R/.concluido ] && continue
    echo "=== início treino aug=$a seed=$k: $(date) ==="
    $PY scripts/train.py --model n --imgsz 640 --batch 16 --seed $k --aug $a > logs/aug_${a}_s$k.log 2>&1 \
      && touch $R/.concluido
    echo "=== fim treino aug=$a seed=$k: $(date) (código $?) ==="
  done
done

# 2) variantes e 3) avaliação
for k in $SEEDS; do
  for a in $AUGS; do
    R=runs/train/yolo26n_sard_640_aug${a}$(run $k)
    [ -f $R/.concluido ] || { echo "PULANDO aug=$a seed=$k (treino não concluído)"; continue; }
    N=$(pre $k)aug${a}_yolo26n
    $PY scripts/make_variants.py --weights $R/weights/best.pt --name $N --imgsz 640
    $PY scripts/make_ncnn_int8.py --only ${N}_640
    for spec in "fp32.onnx|n640 fp32" "int8.onnx|n640 int8 onnx" "int8_ncnn_model|n640 ncnn int8"; do
      f=models/${N}_640_${spec%%|*}
      $PY scripts/evaluate.py --weights $f --data configs/sard.yaml --imgsz 640 --device cpu \
          --out $OUT --obs "aug=$a|seed=$k|${spec#*|}"
    done
  done
done
echo "=== augmentation concluída: $(date) ==="
