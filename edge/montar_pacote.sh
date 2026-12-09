#!/usr/bin/env bash
# Monta edge_pacote/ (e edge_pacote.tar.gz) com tudo que o Orange Pi precisa. Rodar no PC.
set -e
cd "$(dirname "$0")/.."
P=edge_pacote
rm -rf $P && mkdir -p $P/modelos $P/imagens
cp scripts/bench.py edge/setup_pi.sh edge/requirements_pi.txt edge/rodar_bench_pi.sh edge/rodar_bench_nuvem.sh edge/client_bench_gradio.py edge/pipeline.py edge/rodar_pipeline_pi.sh $P/
cp models/yolo26n*.onnx models/yolo26m_640_*.onnx $P/modelos/
cp -r models/yolo26n*_ncnn_model $P/modelos/
# imagens de teste do SARD (as mesmas do benchmark no PC)
cp data/sard/images/test/*.jpg $P/imagens/
tar czf edge_pacote.tar.gz $P
echo "pacote: edge_pacote.tar.gz ($(du -h edge_pacote.tar.gz | cut -f1))"
echo "no Orange Pi:  scp edge_pacote.tar.gz <usuario>@<ip-do-pi>:~ && ssh <usuario>@<ip-do-pi> 'tar xzf edge_pacote.tar.gz && bash edge_pacote/setup_pi.sh'"
