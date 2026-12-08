#!/usr/bin/env bash
# Roda TODOS os benchmarks no Orange Pi. Uso (na placa, dentro da pasta do pacote):
#   bash rodar_bench_pi.sh            # completo
#   N=30 REPS=1 bash rodar_bench_pi.sh  # teste rápido
# Resultado: resultados/bench_orangepi.csv (copie de volta para results/ no PC).
set -u
cd "$(dirname "$0")"
PY=${PY:-~/sar-venv/bin/python}
N=${N:-100}; REPS=${REPS:-3}; IDLE=${IDLE:-15}
OUT=${OUT:-resultados/bench_orangepi.csv}
TEMPOS=${TEMPOS:-resultados/tempos_por_imagem.csv}
mkdir -p resultados
echo "início: $(date -Iseconds) | $(uname -m) | $(nproc) CPUs | governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"

roda () {  # modelo backend imgsz threads
  for r in $(seq $REPS); do
    $PY bench.py --model "$1" --backend "$2" --imgsz "$3" --threads "$4" --n $N --warmup 10 --idle $IDLE \
        --images imagens --out $OUT --tempos $TEMPOS --obs "rep $r" || echo "FALHOU: $1 $2 $3 t$4"
  done
}
imgsz_of () { basename "$1" | grep -oE '_(1024|640|416|320)_' | tr -d _; }

# 1) yolo26n: todas as variantes, ONNX Runtime e NCNN, 4 threads
for f in modelos/yolo26n*.onnx; do roda "$f" onnx "$(imgsz_of "$f")" 4; done
for d in modelos/yolo26n*_ncnn_model; do roda "$d" ncnn "$(imgsz_of "$d")" 4; done
# 2) efeito do nº de threads (modelo base)
for t in 1 2; do
  roda modelos/yolo26n_640_fp32.onnx onnx 640 $t
  roda modelos/yolo26n_640_ncnn_model ncnn 640 $t
done
# 3) yolo26m (o modelo da nuvem) na borda: só para mostrar se é viável
REPS=1 N=20 roda modelos/yolo26m_640_int8.onnx onnx 640 4
REPS=1 N=20 roda modelos/yolo26m_640_fp32.onnx onnx 640 4
echo "fim: $(date -Iseconds)"
