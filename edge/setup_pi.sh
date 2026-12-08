#!/usr/bin/env bash
# Prepara o Orange Pi Zero 3 (Armbian/Debian arm64) para os benchmarks. Rodar UMA vez, na placa.
set -e
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev chrony cpufrequtils
# relógio sincronizado (carimbos de data e hora das medidas)
sudo systemctl enable --now chrony
# governor "performance": clock fixo no máximo, sem variação de frequência entre medidas
echo 'GOVERNOR="performance"' | sudo tee /etc/default/cpufrequtils
sudo systemctl restart cpufrequtils || true
# swap de 1 GB por segurança (o modelo m em FP32 usa ~0,5 GB)
if ! swapon --show | grep -q swapfile; then
  sudo fallocate -l 1G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
fi
python3 -m venv ~/sar-venv
~/sar-venv/bin/pip install --upgrade pip
~/sar-venv/bin/pip install -r "$(dirname "$0")/requirements_pi.txt"
~/sar-venv/bin/python -c "import onnxruntime, ncnn, cv2, psutil; print('OK onnxruntime', onnxruntime.__version__, '| ncnn', ncnn.__version__)"
echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)  freq: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) kHz"
