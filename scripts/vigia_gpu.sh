#!/usr/bin/env bash
# Vigia de temperatura da GPU durante o treino.
# A cada 30 s registra temp/uso/memória em logs/gpu_monitor.csv.
# Se a temperatura ficar >= LIMITE °C por 3 leituras seguidas, interrompe o treino
# (o treino pode ser retomado depois com resume=True; nada se perde além das épocas em andamento).
# Encerra sozinho quando não houver mais treino rodando.
cd "$(dirname "$0")/.."
LIMITE=${LIMITE:-80}  # placa: reduz velocidade ~84°C, desliga ~89°C (nvidia-smi T.Limit)
LOG=logs/gpu_monitor.csv
[ -f $LOG ] || echo "data_hora,temp_C,uso_pct,mem_MiB,ventoinha_pct" > $LOG
altas=0
sleep 5
while pgrep -f "[s]cripts/(treinar_tudo.sh|rodar_seeds.sh|train.py|prune.py)" > /dev/null; do
  linha=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used,fan.speed --format=csv,noheader,nounits | tr -d ' ')
  temp=${linha%%,*}
  echo "$(date '+%F %T'),$linha" >> $LOG
  if [ "$temp" -ge "$LIMITE" ]; then altas=$((altas+1)); else altas=0; fi
  if [ "$altas" -ge 3 ]; then
    echo "$(date '+%F %T') ALERTA: ${temp}°C por 3 leituras seguidas, interrompendo o treino" | tee -a logs/ALERTA_GPU.txt
    pkill -f "[s]cripts/treinar_tudo.sh"; pkill -f "[s]cripts/rodar_seeds.sh"; pkill -f "[s]cripts/train.py"; pkill -f "[s]cripts/prune.py"
    exit 1
  fi
  sleep 30
done
echo "$(date '+%F %T') treino terminou; vigia encerrado" >> $LOG
