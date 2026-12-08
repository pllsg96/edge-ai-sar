# Detecção embarcada de vítimas em imagens aéreas para drones de busca e resgate

Projeto da disciplina **PPGI064 — Aprendizagem de Máquina para Dispositivos de Borda** (PPGI/UFAL), dezembro de 2026.

Detector de pessoas YOLO26 treinado no conjunto SARD, otimizado (quantização INT8, poda, resolução, runtimes) e medido em três camadas: **borda** (Orange Pi Zero 3), **estação local** (Ryzen 5 + RTX 4060) e **nuvem** (Hugging Face Spaces com ZeroGPU, chamada a partir da placa).

📄 **Relatório final completo:** [`docs/Relatorio_final_EdgeAI_SAR.pdf`](docs/Relatorio_final_EdgeAI_SAR.pdf)
📝 **Registro das decisões metodológicas:** [`docs/decisoes.md`](docs/decisoes.md)

**Resultado principal.** Na Orange Pi Zero 3 (4× Cortex-A53, 1 GB de RAM), o **YOLO26n 640 em INT8 no ONNX Runtime**, com calibração por percentil e a primeira convolução em FP32, atinge **recall médio de 0,673** no teste do SARD (só 1,4 ponto abaixo do FP32), ocupa **3,0 MiB**, usa **135 MB de RAM** e roda a **2,26 FPS de ponta a ponta**, sem rede. É 1,5× mais rápido que o mesmo modelo em FP32 e 3,4 a 3,7× mais rápido que a nuvem no ponta a ponta, e fica no joelho da [fronteira de Pareto](#42-fronteira-de-pareto-qualidade--velocidade-nas-três-camadas) entre recall e FPS.

---

## Sumário
1. [Proposta (versão atualizada)](#1-proposta-versão-atualizada)
2. [Estrutura do repositório](#2-estrutura-do-repositório)
3. [Pipeline e como reproduzir](#3-pipeline-e-como-reproduzir)
4. [Resultados](#4-resultados)
5. [Conclusões](#5-conclusões)
6. [Limitações e trabalhos futuros](#6-limitações-e-trabalhos-futuros)
7. [Referências e licenças](#7-referências-e-licenças)

---

## 1. Proposta (versão atualizada)

**Problema.** Em operações de busca e resgate com drones, as imagens são muitas e as pessoas aparecem pequenas, parcialmente encobertas e com fundo variado. A conexão com a nuvem costuma ser ruim ou inexistente, então a detecção precisa rodar no próprio equipamento. Deixar de detectar uma pessoa é muito mais grave que um alarme falso, por isso o **recall** é a métrica de qualidade priorizada.

**Objetivo.** Obter um detector que rode numa placa ARM de baixo custo com a menor perda de qualidade possível e compará-lo com a execução numa estação com GPU e na nuvem, olhando o tempo de ponta a ponta e não só o da inferência.

A tabela abaixo mostra o que mudou ao longo do projeto e por quê.

| Item | Proposta original | O que foi feito | Motivo |
|---|---|---|---|
| Dados | SARD + conjunto complementar | Só o SARD, com **divisão própria por blocos de frames** (anti-vazamento) | A divisão aleatória coloca frames quase idênticos no treino e no teste (11% de vazamento pela dHash); o conjunto complementar saiu do escopo |
| Modelo | YOLOv8n ou YOLO11n | **YOLO26 n** (borda) e **m** (nuvem e referência), pré-treinados no COCO | Versão seguinte da mesma família, disponível no Ultralytics 8.4 |
| Framework de execução | TFLite | **ONNX Runtime e NCNN** na placa; **TensorRT** na GPU | Rodam direto no Linux da placa; o NCNN é feito para ARM |
| Hardware de borda | Smartphone | **Orange Pi Zero 3** (4× Cortex-A53, 1 GB) | Placa ARM de baixo custo, próxima de um computador de bordo de drone |
| Nuvem | Serviço gerenciado | **Hugging Face Spaces com ZeroGPU** (Gradio), CPU e GPU, chamada a partir da placa | Medida de ponta a ponta realista, por cabo |
| Otimizações | INT8, poda, destilação | INT8 pós-treino (com **estudo de calibração**), FP16, poda estruturada 30%, redução e aumento de resolução, combinações | Destilação retirada por decisão da orientação; resolução e calibração acrescentadas |
| Métricas | mAP, latência, energia | mAP50, mAP50-95, P, R, F1; tamanho, GFLOPs, latência (p5/mediana/p95), FPS, RAM, CPU, temperatura, energia na GPU | Energia na placa não medida (decisão da orientação) |
| Estatística | — | **5 sementes** de treino (3 no m) e **bootstrap pareado** (2.000 reamostragens) | Diferenças de 1–3 pontos são da ordem da variação entre treinos |

## 2. Estrutura do repositório

```
configs/          YAML do dataset (sard.yaml)
data/splits/      listas do split anti-vazamento (train/val/test.txt) e relatório de vazamento
scripts/          split, treino, poda, exportação, quantização, avaliação, benchmark, bootstrap, figuras
notebooks/        treino_colab.ipynb: o mesmo treino no Google Colab
edge/             tudo o que roda na Orange Pi (setup, benchmarks, pipeline em paralelo, cliente da nuvem)
hf_space_gradio/  API da nuvem (Space do Hugging Face com ZeroGPU)
results/          CSVs que alimentam as tabelas e figuras (results/figuras/)
docs/             relatório final (PDF) e registro das decisões metodológicas
```

Não versionados (grandes, mas regeneráveis pelos scripts): imagens do dataset (`data/sard/`), pesos (`runs/`, `weights/`), modelos exportados (`models/`), predições por imagem para o bootstrap (`results/preds/`, geradas por `scripts/rodar_preds.sh`) e o pacote da placa (`edge_pacote.tar.gz`).

## 3. Pipeline e como reproduzir

```
SARD (Roboflow, CC BY 4.0)
  └─► 1. split por blocos de frames ─► 2. treino YOLO26 n/m (5 sementes) ─► 3. variantes otimizadas
        (anti-vazamento)                 (RTX 4060 ou Colab)                   ONNX FP32/INT8, NCNN FP32/INT8,
                                                                               poda 30%, TensorRT FP16, 416/320/1024
  ─► 4. avaliação de qualidade (evaluate.py, mesmo código para todos os formatos) ─► 5. bootstrap
  ─► 6. benchmark: estação (CPU/GPU) · Orange Pi (série e pipeline) · nuvem (HF ZeroGPU, chamada da placa)
  ─► 7. resumos e figuras
```

### 3.0 Ambiente (PC)

Python 3.12, Ubuntu, GPU NVIDIA (o treino também roda no Colab, ver 3.2).

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python ultralytics==8.4.215 onnx onnxruntime onnxslim ncnn pnnx \
    torch-pruning sahi pandas matplotlib psutil pillow nvidia-ml-py
```

Versões usadas: ultralytics 8.4.215, torch 2.15, onnxruntime 1.32, ncnn 1.0.20261020, torch-pruning 1.6.1. O TensorRT é opcional (só para a seção da GPU).

### 3.1 Dados e split anti-vazamento

1. Baixe o export YOLO do SARD no Roboflow Universe (`sard_yolo`, versão 1, sem pré-processamento nem augmentation) e extraia em `data/raw/`. A fonte oficial é o IEEE DataPort (DOI [10.21227/ahxm-k331](https://doi.org/10.21227/ahxm-k331)), CC BY 4.0.
2. Refaça a divisão por blocos de 50 frames com faixa de guarda de 5 frames (determinístico, reproduz as listas de `data/splits/`):

```bash
.venv/bin/python scripts/split_sard_por_cena.py
```

Resultado: treino 1.381 imagens (4.412 pessoas), validação 330 (1.213), teste 160 (526); vazamento de 11% → 0% ([`data/splits/vazamento.txt`](data/splits/vazamento.txt)). Detalhes em `docs/decisoes.md` (D1, D3).

### 3.2 Treino

```bash
.venv/bin/python scripts/train.py --model n --imgsz 640 --batch 16 --seed 0   # base da borda
.venv/bin/python scripts/train.py --model m --imgsz 640 --batch 8  --seed 0   # nuvem / referência
.venv/bin/python scripts/train.py --model n --imgsz 416 --batch 16 --seed 0   # treino nativo em resolução menor (também 320 e 1024)
.venv/bin/python scripts/train.py --model n --imgsz 640 --aug aereo           # experimento de augmentation (padrao | aereo | nenhum)
```

Até 150 épocas, parada após 30 sem melhora, treino determinístico. Para todas as sementes e variantes de uma vez: `bash scripts/rodar_seeds.sh` (sementes 1–4) e `bash scripts/rodar_aug.sh`. O `scripts/vigia_gpu.sh` interrompe o treino se a GPU passar de 80 °C. No Colab: [`notebooks/treino_colab.ipynb`](notebooks/treino_colab.ipynb) (mesmo código).

### 3.3 Otimizações

```bash
# poda estruturada de 30% dos canais + 50 épocas de fine-tuning
.venv/bin/python scripts/prune.py --weights runs/train/yolo26n_sard_640/weights/best.pt --ratio 0.3 --epochs 50
# exportação ONNX FP32/INT8 (MinMax) e NCNN, por resolução
.venv/bin/python scripts/make_variants.py --weights runs/train/yolo26n_sard_640/weights/best.pt --name yolo26n --imgsz 640 416 320
# NCNN INT8 (calibração ACIQ)
.venv/bin/python scripts/make_ncnn_int8.py
# INT8 recomendado: calibração por percentil + primeira convolução em FP32
.venv/bin/python scripts/calib_int8.py --fp32 models/yolo26n_640_fp32.onnx --method Percentile --first-fp32
# TensorRT FP16 (GPU)
.venv/bin/python scripts/export_trt.py
```

A quantização é sempre estática, calibrada com 200 imagens de treino; no ONNX Runtime a decodificação da cabeça fica em FP32 (D8).

### 3.4 Avaliação de qualidade e estatística

```bash
.venv/bin/python scripts/evaluate.py --weights models/yolo26n_640_int8_pct_c0.onnx --data configs/sard.yaml --mode full --device cpu \
    --save-preds results/preds/n640_int8_pct_c0_s0.npz
.venv/bin/python scripts/resumo_seeds.py        # média ± desvio entre sementes -> results/resumo_seeds.csv
.venv/bin/python scripts/bootstrap.py --B 2000  # IC 95% e diferenças pareadas -> results/bootstrap*.csv
```

O mesmo `evaluate.py` avalia `.pt`, `.onnx` e NCNN (validado contra o `val()` do Ultralytics), no teste do SARD, com limiar de confiança 0,25.

### 3.5 Benchmark na estação local

```bash
bash scripts/rodar_bench.sh        # CPU (Ryzen), ONNX Runtime FP32/INT8
bash scripts/rodar_bench_gpu.sh    # RTX 4060: PyTorch e TensorRT FP32/FP16, energia pelo NVML
```

### 3.6 Benchmark na Orange Pi Zero 3

Passo a passo completo, do SD card ao CSV: [`edge/GUIA_SDCARD.md`](edge/GUIA_SDCARD.md). Em resumo:

```bash
bash edge/montar_pacote.sh                                   # no PC: modelos + imagens de teste + scripts
scp edge_pacote.tar.gz orangepi@<ip-da-placa>:~
ssh -t orangepi@<ip-da-placa> 'tar xzf edge_pacote.tar.gz && bash edge_pacote/setup_pi.sh'
ssh orangepi@<ip-da-placa> 'cd edge_pacote && nohup bash rodar_bench_pi.sh > bench.log 2>&1 &'
# na placa: série × pipeline em paralelo
python pipeline.py --model modelos/yolo26n_640_int8.onnx --modo serie --infer-threads 4
python pipeline.py --model modelos/yolo26n_640_int8.onnx --modo pipeline --infer-threads 4
```

O `setup_pi.sh` fixa o governor em `performance`. Cada variante: 3 execuções de 100 imagens de teste, com o tempo de cada imagem gravado.

### 3.7 Nuvem (Hugging Face Spaces, ZeroGPU)

O código do Space está em [`hf_space_gradio/`](hf_space_gradio/) (Gradio; `device=cpu` usa ONNX Runtime, `device=gpu` usa PyTorch numa GPU alocada a cada chamada). A medida é feita **a partir da Orange Pi**, por cabo:

```bash
HF_TOKEN=<seu token> bash edge/rodar_bench_nuvem.sh https://<usuario>-<space>.hf.space "cabo"
python scripts/resumo_nuvem.py     # -> results/bench_nuvem_hf_resumo.csv
```

O token é opcional (só aumenta a cota do ZeroGPU) e é lido da variável de ambiente.

### 3.8 Figuras

```bash
.venv/bin/python scripts/gerar_figuras.py    # -> results/figuras/*.png
```

## 4. Resultados

Todos os números de qualidade são do **teste do SARD (160 imagens, 526 pessoas)**, média ± desvio entre 5 sementes (3 no m). As tabelas completas (18 no total) estão no [relatório final](docs/Relatorio_final_EdgeAI_SAR.pdf).

### 4.1 Tabela final: as três camadas

| Camada | Modelo, precisão e runtime | Recall (média ± dp) | mAP50 | MiB | Inferência (ms) | Ponta a ponta (ms) | FPS | RAM / energia |
|---|---|---|---|---|---|---|---|---|
| **Borda** (Orange Pi Zero 3) | **n 640 INT8 ONNX, percentil + 1ª conv FP32** ⭐ | **0,673 ± 0,013** | **0,705** | **3,0** | **331** | **442** | **2,26** | **135 MB** |
| | n 640 INT8 ONNX, MinMax | 0,655 ± 0,022 | 0,688 | 3,0 | 322 | 416 | 2,40 | 133 MB |
| | n 640 FP32 NCNN | 0,687 ± 0,013 | 0,724 | 9,4 | 452 | 545 | 1,83 | 189 MB |
| | n 640 FP32 ONNX | 0,687 ± 0,013 | 0,724 | 9,4 | 580 | 675 | 1,48 | 180 MB |
| | n 416 nativo FP32 NCNN | 0,588 ± 0,025 | 0,625 | 9,3 | 184 | 259 | 3,86 | 130 MB |
| | n 1024 INT8 ONNX | 0,706 ± 0,027 | 0,749 | 3,2 | 846 | 997 | 1,00 | 205 MB |
| | m 640 INT8 ONNX | 0,674 ± 0,021 | 0,696 | 20,4 | 2.552 | 2.648 | 0,38 | 207 MB |
| **Estação** (RTX 4060 · Ryzen 5 3400G) | m 640 TensorRT FP16 (GPU) | 0,730 ± 0,017 | 0,761 | — | 3,00 | — | 333* | 107 mJ |
| | n 640 TensorRT FP16 (GPU) | 0,687 ± 0,013 | 0,724 | — | 0,91 | — | 1.104* | 12 mJ |
| | n 640 FP32 ONNX (CPU) | 0,687 ± 0,013 | 0,724 | 9,4 | 41,3 | — | 24* | — |
| **Nuvem** (HF ZeroGPU, chamada da placa) | m 1024 FP32 PyTorch (GPU) | 0,757† | 0,780† | ≈ 78 | 42 | 1.495 | 0,67 | — |
| | m 640 FP32 PyTorch (GPU) | 0,730 ± 0,017 | 0,761 | 77,9 | 37 | 1.619 | 0,62 | — |
| | n 640 FP32 ONNX (CPU) | 0,687 ± 0,013 | 0,724 | 9,4 | 218 | 1.747 | 0,57 | — |

Inferência: mediana por imagem (na nuvem, média no servidor). Ponta a ponta na borda: leitura e pré-processamento + inferência + NMS, em série; na nuvem: do envio da imagem pela placa até a resposta. * Só a inferência, sem leitura da imagem. † Uma semente. Energia: incremental por inferência na GPU (NVML). Fontes: `results/resumo_seeds.csv`, `results/bench_orangepi_faixa.csv`, `results/orangepi_tempos_calib.csv`, `results/bench_gpu_faixa.csv`, `results/bench_nuvem_hf_resumo.csv`.

### 4.2 Fronteira de Pareto: qualidade × velocidade nas três camadas

![Fronteira de Pareto: recall médio × FPS nas três camadas (borda, estação e nuvem)](results/figuras/pareto_recall_fps.png)

Cada ponto é uma variante medida, com o recall médio entre sementes no eixo vertical e o FPS em escala log no eixo horizontal. O formato indica a camada: **triângulo** para a borda (Orange Pi Zero 3), **bola cheia** para a estação local (verde para a CPU Ryzen 5 3400G, roxo para a GPU RTX 4060) e **círculo vazado** para a nuvem. Na borda, na CPU da estação e na nuvem, o FPS é de ponta a ponta (leitura e pré-processamento + inferência + NMS). Na GPU, é só a inferência, com a imagem já na GPU, que foi o que se mediu ali.

A linha tracejada é a **fronteira de Pareto da borda**: as variantes da placa para as quais nenhuma outra é, ao mesmo tempo, mais rápida e com mais recall. Os triângulos claros são dominados. O n 640 FP32 no ONNX Runtime, por exemplo, perde para o mesmo modelo no NCNN, e o m 640 INT8 perde para o n 1024 INT8.

- **Borda.** O modelo recomendado (triângulo laranja) fica no **joelho** da fronteira. Para a esquerda, cada ponto de recall custa muito FPS: o n 1024 ganha 3 pontos e cai para 1 FPS, e o m 640 ganha 6 pontos e cai para 0,2 FPS. Para a direita, cada FPS a mais custa muito recall: o n 416 perde 9 pontos e o n 320, 18.
- **Estação.** Os mesmos modelos rodam de 6 a 13× mais rápido na CPU do Ryzen (n 640 a ~16 FPS de ponta a ponta) e de 330 a 1.100 FPS de inferência na GPU. A forma da curva se repete: mais resolução ou capacidade dá mais recall e custa velocidade. Quem decide o ponto de operação é o hardware disponível no drone.
- **Nuvem.** Tem o melhor recall (m 1024), mas fica abaixo de 0,7 FPS, porque a rede domina o tempo. Ela fica à esquerda da própria borda.

Os pontos e a fronteira são gerados por `scripts/gerar_figuras.py`: a borda a partir dos valores da Tabela 4.1, e a estação e a nuvem direto de `bench_desktop_cpu_faixa.csv`, `bench_gpu_faixa.csv` e `bench_nuvem_hf_resumo.csv`.

![Exemplo de detecção no teste do SARD: acertos em verde, erros em vermelho/laranja](results/figuras/exemplo_acertos_erros.jpg)

![Recall das variantes](results/figuras/recall_variantes.png)

### 4.3 Na nuvem, a rede domina

![Tempo de ponta a ponta na nuvem, separado em servidor e rede + fila](results/figuras/nuvem_tempo.png)

Entre 1,2 e 1,5 s de cada chamada são rede e fila. Trocar a CPU pela GPU corta a inferência do m 640 de 537 para 37 ms, mas o ponta a ponta cai só de 2,05 para 1,62 s.

### 4.4 Calibração do INT8

| Calibração do INT8 (n 640) | Recall | Δ recall vs FP32 (pontos) | Inferência na placa (ms) |
|---|---|---|---|
| FP32 (referência) | 0,687 ± 0,013 | — | 580 |
| MinMax | 0,655 ± 0,022 | −3,2 ± 1,7 | 323 |
| Entropia | 0,652 ± 0,032 | −3,5 ± 2,5 | — |
| Percentil 99,999 | 0,664 ± 0,022 | −2,3 ± 1,5 | 328 |
| MinMax + 1ª conv em FP32 | 0,665 ± 0,020 | −2,2 ± 1,3 | — |
| **Percentil + 1ª conv em FP32** | **0,673 ± 0,013** | **−1,4 ± 0,2** | **331** |

Fonte: `results/resumo_calib.csv`, `results/orangepi_tempos_calib.csv`.

### 4.5 O que é diferença real e o que é ruído

![Diferenças pareadas de recall com IC 95% por bootstrap](results/figuras/bootstrap_recall.png)

Com só 160 imagens de teste, cada variante tem intervalo de ±3 pontos, mas as diferenças pareadas são bem mais estreitas (±0,8 a ±2,3), porque as variantes erram nas mesmas imagens difíceis. Só o recall do n 1024 contra o m 640 empata. Fonte: `results/bootstrap_dif.csv`.

### 4.6 Data augmentation

![Recall com augmentation padrão, aérea e nenhuma](results/figuras/augmentation.png)

Sem augmentation o recall cai ~14 pontos (a rede decora as 1.381 imagens). A versão "aérea" (rotação livre, flip vertical, escala ±90%) perde ~5 pontos, provavelmente porque girar caixas alinhadas aos eixos gera caixas frouxas e porque a câmera do SARD é oblíqua. Fonte: `results/resumo_aug.csv`.

### 4.7 Outros resultados

| Medida | Resultado | Fonte |
|---|---|---|
| INT8 por hardware | −44% de latência no ARM com ONNX Runtime; −6% no NCNN; 5–13% no Ryzen (sem VNNI) e até 16% **mais lento** em algumas variantes | `results/bench_orangepi_faixa.csv`, `results/bench_desktop_cpu_faixa.csv` |
| Poda estruturada 30% | −5,4 pontos de recall; acelera na CPU, não na GPU (canais irregulares subutilizam os Tensor Cores) | `results/avaliacao_seeds.csv`, `results/bench_gpu_faixa.csv` |
| Resolução × capacidade | n 1024 e m 640 rendem ~+4 pontos de mAP50 cada sobre o n 640; o n 1024 faz isso com 4,7× menos GFLOPs | `results/resumo_seeds.csv`, `results/complexidade.csv` |
| Treino nativo em 416/320 | +6 a +9 pontos de recall sobre rodar o n 640 numa entrada menor | `results/resumo_seeds.csv` |
| Pipeline em paralelo na placa | +7 a 9% de FPS e latência por imagem quase 3× maior | `results/orangepi_pipeline_fila1.csv` |
| GPU (TensorRT FP16) | n 640 em 0,91 ms (1.104 FPS), ~12× mais rápido que o PyTorch com batch 1 | `results/bench_gpu_faixa.csv` |
| Variação da latência | Na placa, o p95 fica no máximo 5% acima da mediana | `results/bench_orangepi_faixa.csv` |

## 5. Conclusões

1. **É viável detectar pessoas em imagens aéreas numa placa ARM de baixo custo, sem conexão**, com perda pequena de qualidade: n 640 INT8 com recall de 0,673 a 2,26 FPS na Orange Pi Zero 3. A ~2 FPS, com o drone a 10 m/s, a placa analisa um quadro a cada 4–5 m percorridos, o que é compatível com a varredura de uma área.
2. **A calibração importa mais que o runtime no INT8.** Percentil + primeira convolução em FP32 reduziu a perda de recall de 3,2 para 1,4 ponto, com custo de +2,5% de latência, e tornou o QAT desnecessário.
3. **O ganho de cada otimização depende do hardware e do runtime.** O mesmo INT8 acelera 44% no ARM com ONNX Runtime, 6% no NCNN e quase nada (ou piora) num x86 sem VNNI; a poda acelera na CPU e não na GPU. A escolha só pôde ser feita medindo no alvo.
4. **Para pessoas pequenas, resolução rende tanto quanto capacidade**, com muito menos cálculo (n 1024 ≈ m 640 com 4,7× menos GFLOPs).
5. **Na nuvem, a rede domina o tempo** (1,2–1,5 s por imagem, mesmo por cabo). A borda é 3,4 a 3,7× mais rápida no ponta a ponta; a nuvem só se justifica pela qualidade (~6 pontos de recall a mais). Uma arquitetura híbrida faz sentido: a borda detecta em tempo real e envia à nuvem, quando houver conexão, só os quadros duvidosos.
6. **Numa placa de 4 núcleos, executar em série é melhor que em pipeline**: o pipeline quase triplica a latência por imagem para ganhar 7–9% de FPS.
7. **A augmentation padrão do Ultralytics foi a melhor**; a "aérea" com rotação livre piorou.
8. **Uma semente não basta para diferenças de 1–3 pontos.** Duas conclusões tiradas só da semente 0 mudaram com as médias; o bootstrap pareado confirmou que as diferenças principais são reais.

## 6. Limitações e trabalhos futuros

- A placa estava sem cooler nas medidas de 01/12 (80–86 °C); as comparações foram intercaladas na mesma sessão, mas os FPS absolutos dessas medidas saem 3–7% abaixo.
- Teste pequeno (160 imagens) e um só domínio (SARD); a divisão por blocos impede comparar diretamente com trabalhos que usam a divisão aleatória.
- Energia medida só na GPU; na placa, não.
- Nuvem gratuita (ZeroGPU, GPU alocada por chamada) e uma só rede (cabo doméstico, o melhor caso).
- Trabalhos futuros: medir com refrigeração e energia na placa; destilação m 1024 → n; SAHI ou cabeça P2 para pessoas pequenas; detectores feitos para ARM (NanoDet-Plus, PP-PicoDet) e hardware com caminho de 8 bits (ARMv8.2 com SDOT, NPU).

## 7. Referências e licenças

- **SARD**: S. Sambolek e M. Ivašić-Kos, "Automatic person detection in search and rescue operations using deep CNN detectors", *IEEE Access*, 2021. Dados em CC BY 4.0, DOI [10.21227/ahxm-k331](https://doi.org/10.21227/ahxm-k331).
- **YOLO26 / Ultralytics**: G. Jocher et al., Ultralytics, AGPL-3.0.
- **Machine Learning Systems** (V. J. Reddi et al., MLSysBook), base das técnicas de otimização.
- Lista completa de referências no relatório final.
