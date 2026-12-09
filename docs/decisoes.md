# Registro de decisões metodológicas

Cada entrada registra o problema, a evidência, a decisão e a justificativa. Os números de qualidade são do teste do SARD (160 imagens, 526 pessoas), com limiar de confiança 0,25. Quando a entrada traz o valor de uma só semente, isso é indicado; as médias entre sementes estão no README e no relatório final (`docs/Relatorio_final_EdgeAI_SAR.pdf`).

---

## D1 — Fonte do SARD: redistribuição CC BY 4.0 (Roboflow), não o IEEE DataPort

- **Problema:** o SARD oficial (IEEE DataPort, DOI 10.21227/ahxm-k331) exige assinatura.
- **Evidência:** a licença declarada é CC BY 4.0, que permite redistribuição com atribuição.
- **Decisão:** usar a cópia `sard_yolo` do Roboflow Universe, já em YOLO com a classe única `person`, exportada sem pré-processamento e sem augmentation (versão 1).
- **Validação da cópia:** 1.981 imagens (o mesmo número do artigo original), todas em 1920×1080, 6.532 caixas, nenhuma imagem vazia, caixa inválida ou duplicata exata (MD5).
- **Citação:** Sambolek e Ivašić-Kos, *IEEE Access*, 2021, e o DOI do DataPort.

## D2 — Divisão do SARD por blocos de frames (anti-vazamento)

- **Problema:** o SARD é composto por frames de vídeo (`gss1`…`gss2104`). A divisão do Roboflow (70/20/10) é aleatória por imagem, então frames vizinhos, quase idênticos, caem no treino e no teste.
- **Evidência:** 182 das 198 imagens de teste tinham o frame vizinho (n±1) no treino. Pela distância dHash de 256 bits até a imagem mais parecida do treino, 11,1% do teste e 11,6% da validação estavam a até 10 bits, ou seja, praticamente iguais.
- **Consequência se não corrigido:** o mAP e o recall ficariam inflados e, principalmente, as perdas causadas pelas otimizações tenderiam a ficar mascaradas, porque o modelo acertaria cenas já memorizadas.
- **Decisão:** `scripts/split_sard_por_cena.py` (seed 0):
  1. ordena as imagens pelo número do frame;
  2. forma blocos contíguos de 50 frames (40 blocos);
  3. sorteia blocos inteiros para treino, validação e teste, na proporção 70/20/10;
  4. aplica uma faixa de guarda de 5 frames: descarta imagens de validação ou teste a até 5 posições de um frame de treino.

| Divisão | Imagens | Pessoas | Até 10 bits do treino, antes | Depois |
|---|---|---|---|---|
| Treino | 1.381 | 4.412 | — | — |
| Validação | 330 | 1.213 | 11,6% | 0,0% |
| Teste | 160 | 526 | 11,1% | 0,0% |
| Descartadas | 110 | — | — | — |

- **Custo:** 110 imagens (5,6%) e a perda de comparabilidade direta com trabalhos que usam a divisão aleatória.
- **Reprodutibilidade:** listas em `data/splits/{train,val,test}.txt`; o mapeamento de cada imagem para bloco e divisão está em `data/splits/sard_blocos.csv`, e o relatório de vazamento em `data/splits/vazamento.txt`.

## D3 — Modelo: YOLO26 (n na borda, m na nuvem) e NMS no pós-processamento

- **Decisão:** usar o YOLO26 (Ultralytics 8.4.215), pré-treinado no COCO: o `n` (2,5 M parâmetros) como candidato para a borda e o `m` (21,8 M) como referência de qualidade e modelo da nuvem. O YOLO11 ficou fora por prazo.
- **NMS:** o modo sem NMS do YOLO26 é opcional na exportação, e a exportação para NCNN não o suporta. Para comparar formatos de forma justa, todos são exportados com saída crua, e o NMS é aplicado no pós-processamento (`scripts/bench.py`, OpenCV `NMSBoxes`, IoU 0,7). Seu tempo entra separado (`post_ms`) e é desprezível com poucas pessoas por imagem.
- **Validação do benchmark:** em 20 imagens, ONNX e NCNN produzem detecções idênticas entre si, e as caixas diferem em ~1,5 px das do Ultralytics, por causa do letterbox quadrado (640×640) do benchmark contra o retangular do Ultralytics.

## D4 — Treino local na RTX 4060, com notebook do Colab para reprodução

- **Problema:** a proposta previa o treino no Colab, cuja versão gratuita desconecta e tem cota de GPU limitada.
- **Evidência:** na RTX 4060, ~20 s por época no `n` e ~45 s no `m` (640 px).
- **Decisão:** treinar localmente na RTX 4060 (8 GB) e entregar `notebooks/treino_colab.ipynb`, que roda o mesmo `scripts/train.py` no Colab. O único treino feito no Colab foi o `m` em 1024 (A100).
- **Verificação:** o `yolo26n` só com pesos do COCO tem recall 0,387 na validação do SARD; após 2 épocas de ajuste, 0,648, o que confirma que o pipeline aprende.

## D5 — Escopo

- **Fora do escopo, por decisão da orientação:** destilação m → n e medição de energia na placa. A energia por inferência foi medida só na GPU (NVML).
- **Nuvem:** só no Hugging Face Spaces (D12).
- **Poda:** um único nível (30% dos canais).

## D6 — INT8 no ONNX Runtime: manter a decodificação da cabeça em FP32

- **Problema:** com a quantização estática INT8 do grafo inteiro (QDQ, calibração com 200 imagens de treino), o mAP foi **0,000** em todas as resoluções.
- **Causa:** a saída do YOLO concatena num único tensor as coordenadas das caixas (0 a 640) e os scores (0 a 1). Com uma escala única de 8 bits (~2,5 px por nível), todos os scores são arredondados para zero.
- **Decisão:** excluir da quantização os 19 nós de decodificação da cabeça (Reshape, Concat, Sigmoid, Sub, Add, Div, Mul). Todas as convoluções, inclusive as da cabeça, continuam em INT8. A opção `--quantize-head` de `scripts/make_variants.py` reproduz a falha.
- **Resultado (semente 0, n 640):** recall 0,696 → 0,669; tamanho 9,4 → 3,0 MiB.

## D7 — INT8 no ONNX Runtime: calibração por percentil e primeira convolução em FP32

- **Problema:** com a calibração MinMax, o INT8 perde 3,2 ± 1,7 pontos de recall no n 640 (5 sementes). Poucos valores extremos definem a escala de cada ativação e desperdiçam a resolução de 8 bits.
- **Testes (5 sementes, `scripts/calib_int8.py`):**

| Calibração | Recall | Δ recall vs FP32 (pontos) |
|---|---|---|
| FP32 (referência) | 0,687 ± 0,013 | — |
| MinMax | 0,655 ± 0,022 | −3,2 ± 1,7 |
| Entropia | 0,652 ± 0,032 | −3,5 ± 2,5 |
| Percentil 99,999 | 0,664 ± 0,022 | −2,3 ± 1,5 |
| MinMax + 1ª conv em FP32 | 0,665 ± 0,020 | −2,2 ± 1,3 |
| **Percentil + 1ª conv em FP32** | **0,673 ± 0,013** | **−1,4 ± 0,2** |

- **Decisão:** a variante recomendada para a borda usa percentil e a primeira convolução em FP32. A primeira convolução recebe os pixels da imagem, tem só 3 canais de entrada e é a camada mais sensível ao arredondamento. O custo na placa é de +8 ms de inferência (+2,5%). Com isso, o treino com quantização (QAT) não foi necessário.
- **Nota de engenharia:** a calibração por histograma do ONNX Runtime guarda as ativações de todas as imagens na memória (mais de 16 GB em 640 com 200 imagens); a coleta é feita em blocos de 8 imagens.

## D8 — Resolução: treinar na resolução de uso

- **Problema:** rodar o modelo treinado em 640 numa entrada menor derruba o recall, porque as pessoas, que já têm ~12 px na entrada de 640, ficam com ~6–8 px.
- **Decisão:** treinar o `n` nativamente em 416 e 320, com os mesmos hiperparâmetros. Também foi treinado em 1024, para medir o ganho de resolução.
- **Resultado (5 sementes):** o treino nativo recupera de 6 a 9 pontos de recall em relação a rodar o n 640 numa entrada menor, sem custo de inferência (mesma arquitetura). Em 1024, o `n` ganha +3,0 pontos de recall e +4,3 de mAP50 sobre o 640, o mesmo ganho de trocar o `n` pelo `m`, com 4,7× menos GFLOPs.

## D9 — INT8 no NCNN: calibração ACIQ

- **Ferramentas:** `ncnn2table` e `ncnn2int8` oficiais, compiladas do código-fonte do NCNN, com as mesmas 200 imagens de calibração do ONNX.
- **Problema:** com o método padrão (KL), o recall do n 640 caiu de 0,696 para 0,473 (semente 0). A precisão subiu, sinal de que as confianças foram comprimidas para baixo do limiar.

| Calibração NCNN INT8 (n 640, semente 0) | mAP50 | Recall |
|---|---|---|
| KL (padrão) | 0,626 | 0,473 |
| KL, cabeça em FP32 | 0,624 | 0,464 |
| KL, cabeça e atenção em FP32 | 0,629 | 0,462 |
| **ACIQ** | **0,713** | **0,692** |

- **Causa:** o KL corta as caudas das ativações, que aqui carregam informação (objetos pequenos e raros geram ativações altas e raras). O ACIQ calcula o corte analiticamente e preserva mais da faixa.
- **Decisão:** NCNN INT8 com ACIQ em todas as variantes (`scripts/make_ncnn_int8.py`). Com 5 sementes, a perda média é de −3,8 ± 2,1 pontos de recall.

## D10 — Poda estruturada de 30%

- **Tipo:** estruturada. Canais inteiros são removidos pelo critério da norma L2, com o Torch-Pruning 1.6 (DepGraph), na mesma fração em todas as camadas podáveis. A poda não estruturada foi descartada porque não reduz tamanho nem latência sem suporte a esparsidade.
- **Obstáculos no YOLO26 e soluções** (`scripts/prune.py`, `scripts/sar_modules.py`):
  1. Blocos C3k2/C2f usam conv + `.split()`, o que quebra o DepGraph. Solução: `sar_modules.C2fV2` troca a conv dividida por duas convs com os pesos copiados; a saída do modelo é idêntica (diferença máxima 0,0).
  2. Camadas com atenção (C2PSA): o `qkv.view().split()` é confundido com divisão de canais. Solução: uma conv 1×1 substituta durante a análise, e o mesmo corte aplicado depois à camada real. Essas camadas e a cabeça Detect não são podadas por dentro.
  3. `round_to=8` cortava metade das camadas pequenas. Solução: `round_to=None`.
  4. Controle: com poda de 0%, o mAP do modelo processado é idêntico ao original.
- **Resultado:** 2,53 M → 1,76 M parâmetros (−31%) e 6,0 → 4,0 GFLOPs (−34%). Sem ajuste fino o mAP cai a zero, então são feitas 50 épocas de ajuste fino (lr0 = 0,002). Custo final: −5,4 pontos de recall (5 sementes).
- **Efeito no hardware:** acelera na CPU (−21% no Ryzen), mas não na GPU, porque os números irregulares de canais subutilizam os Tensor Cores.

## D11 — Várias sementes e bootstrap pareado

- **Problema:** com uma só semente, diferenças de 1 a 3 pontos entre variantes são da ordem da variação entre treinos. Na semente 0, por exemplo, o INT8 do NCNN parecia perder só 0,4 ponto de recall, e a média de 5 sementes mostrou −3,8.
- **Decisão:** treinar cada configuração do `n` com 5 sementes (0–4) e o `m` 640 com 3 (`scripts/rodar_seeds.sh`), reportar média ± desvio e calcular cada efeito semente a semente. A incerteza do teste é estimada por bootstrap pareado (`scripts/bootstrap.py`, 2.000 reamostragens das 160 imagens, os mesmos sorteios para todas as variantes).
- **Latência:** não é repetida por semente, porque depende só da arquitetura; as medidas usam os modelos da semente 0.

## D12 — Nuvem no Hugging Face Spaces com ZeroGPU (Gradio)

- **Problema:** contas gratuitas do Hugging Face não criam mais Spaces Docker nem Gradio em CPU básica; o único hardware gratuito disponível é o ZeroGPU.
- **Decisão:** um Space Gradio com ZeroGPU (`hf_space_gradio/`). O endpoint `detect` aceita `device=cpu` (ONNX Runtime na CPU do host, o mesmo pipeline do benchmark) e `device=gpu` (Ultralytics/PyTorch numa GPU alocada a cada chamada).
- **Consequências para as medidas:**
  - na GPU há fila e alocação por chamada; o tempo do servidor inclui essa espera, e o tempo de inferência é medido à parte;
  - a imagem vai em base64 (~33% maior que o JPEG), e a chamada tem duas etapas HTTP (envio e resultado), o que entra no tempo de rede;
  - por causa da cota diária de GPU, o modo GPU usa 30 imagens por repetição.
- **Medida:** de ponta a ponta, a partir da própria Orange Pi, por cabo (`edge/rodar_bench_nuvem.sh`).
- **Alternativas descartadas:** planos pagos e serviços fora do Hugging Face com CPU insuficiente.
