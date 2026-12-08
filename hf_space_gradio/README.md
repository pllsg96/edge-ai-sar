---
title: SAR Person Detector
emoji: 🚁
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
python_version: "3.10"
app_file: app.py
pinned: false
---

API de detecção de pessoas em imagens aéreas (YOLO26, SARD), cenário "nuvem" do projeto Edge AI SAR.
Roda num Space ZeroGPU: `device=cpu` usa onnxruntime na CPU do host (mesmo pipeline do benchmark);
`device=gpu` usa PyTorch/Ultralytics numa GPU alocada pelo ZeroGPU a cada chamada (com fila).
