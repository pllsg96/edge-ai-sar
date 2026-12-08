# Registro de decisões metodológicas

Cada entrada registra: problema, evidência, decisão e justificativa. Serve de base para a seção de Metodologia e para as Ameaças à Validade.

---

## D1 — Fonte do SARD: redistribuição CC BY 4.0 (Roboflow), não o IEEE DataPort
**Data:** 18/11/2026

- **Problema:** o SARD oficial (IEEE DataPort, DOI 10.21227/ahxm-k331) exige assinatura paga.
- **Evidência:** a página do DataPort diz "Subscription Required". A licença declarada é CC BY 4.0, que permite redistribuição com atribuição.
- **Decisão:** usar a cópia `sard_yolo` do Roboflow Universe, já em YOLO com a classe única `person`, exportada sem pré-processamento e sem augmentation (versão 1, 18/11/2026).
- **Validação da cópia:**
  - 1.981 imagens, o mesmo número do paper original;
  - todas em 1920×1080;
  - 6.532 caixas;
  - nenhuma imagem vazia, caixa inválida ou duplicata exata (MD5).
- **Citar:** o paper do SARD (Sambolek & Ivasic-Kos, IEEE Access, 2021) e o DOI do DataPort.

## D2 — Fonte do HERIDAL e correção de tamanho no XML
**Data:** 18/11/2026

- **Fonte:** Zenodo, DOI 10.5281/zenodo.5662350 (P. Pyrrö, Aalto). É a versão Pascal VOC usada pelo detector AIR. O original é de Božić-Štulić, Marušić & Gotovac (2019); o site oficial (ipsar.fesb.unist.hr) estava fora do ar em 18/11/2026.
- **Uso:** só o split de teste (101 imagens, 337 pessoas), para avaliar generalização. **Nunca** para treino nem para ajuste de hiperparâmetros.
- **Problema:** em `test_MED_0001`, `0002`, `0004` e `0006`, a imagem real tem 4000×2250, mas o XML declara 4000×3000.
- **Evidência:** todas as caixas cabem em 4000×2250. Recortes visuais mostram que as caixas estão sobre as pessoas usando as coordenadas em pixels da imagem real.
- **Decisão:** normalizar as coordenadas pelo tamanho real da imagem (`scripts/convert_heridal.py`).

## D3 — Re-split do SARD por blocos de frames (anti-vazamento)
**Data:** 18/11/2026

- **Problema:** o SARD é composto por frames de vídeo (`gss1`…`gss2104`). O split do Roboflow (70/20/10) é aleatório por imagem, então frames vizinhos, quase idênticos, caem em treino e em teste.
- **Evidência:**
  - 182 das 198 imagens de teste tinham o frame n±1 no treino.
  - Pela distância dHash de 256 bits até a imagem mais parecida do treino, 11,1% do teste e 11,6% da validação estavam a ≤10 bits, ou seja, praticamente iguais. Pares inspecionados visualmente mostram a mesma cena, com as mesmas pessoas e a mesma pose.
- **Consequência se não corrigido:** o mAP e o recall no teste do SARD ficariam inflados. Pior para este trabalho, as perdas causadas pelas otimizações (INT8, resolução, poda) tenderiam a ficar mascaradas, porque o modelo acerta cenas que já memorizou.
- **Decisão:** `scripts/split_sard_por_cena.py` (seed=0):
  1. ordena as imagens pelo número do frame;
  2. forma blocos contíguos de 50 frames (40 blocos);
  3. sorteia blocos inteiros para treino, validação e teste, na proporção 70/20/10;
  4. aplica uma **faixa de guarda de 5 frames**: descarta frames de validação ou teste a até 5 posições de um frame de treino, porque as fronteiras entre blocos ainda eram quase idênticas.

**Resultado** (`data/splits/vazamento.txt`):

| Split | Imagens | Pessoas | ≤10 bits do treino, antes | ≤10 bits do treino, depois |
|---|---|---|---|---|
| train | 1.381 | 4.412 | n/a | n/a |
| val | 330 | 1.213 | 11,6% | 0,0% |
| test | 160 | 526 | 11,1% | 0,0% |
| descartadas | 110 | n/a | n/a | n/a |

- **Trade-off:** perdemos 110 imagens (5,6%), e os números deixam de ser diretamente comparáveis com trabalhos que usam o split aleatório. A comparação com a literatura não é o objetivo; a generalização é medida no HERIDAL.
- **Reprodutibilidade:** as listas ficam em `data/splits/{train,val,test}.txt`. O mapeamento de cada imagem para bloco, split novo e split original está em `data/splits/sard_blocos.csv`.
- **Possível extra (se houver tempo):** treinar o `n` também no split aleatório original e reportar quanto ele infla as métricas.

## D4 — Modelo: YOLO26 (n na borda, m na nuvem)
**Data:** 18/11/2026 (revisada em 19/11/2026)

- **Decisão:** usar só o YOLO26. O YOLO11 fica fora por causa do prazo (09/12/2026).
- **Tamanhos:** `yolo26n` tem 2,57 M parâmetros e 5,3 MB; `yolo26m` tem 21,9 M parâmetros e 42 MB. Os pesos pré-treinados no COCO estão em `weights/`.
- **Correção (19/11):** a justificativa original era que o YOLO26 dispensa NMS. Na versão usada (Ultralytics 8.4.215), porém:
  - o modo end-to-end, sem NMS, é **opcional** na exportação (`nms=False`); o padrão é a saída crua com NMS;
  - a exportação para **NCNN não suporta** o modo end-to-end (o exportador o desativa).
- **Consequência:** para comparar formatos de forma justa, todos são exportados com saída crua e o NMS é aplicado no pós-processamento (`scripts/bench.py`, OpenCV `NMSBoxes`, IoU 0,7). O custo do NMS entra no tempo `post_ms`, medido separadamente. Com poucas pessoas por imagem, ele é desprezível (~0,5 ms no PC).
- **Validação do pipeline de benchmark:** em 20 imagens, ONNX e NCNN produzem detecções idênticas entre si, e as caixas diferem em ~1,5 px das do Ultralytics. A diferença vem do letterbox quadrado 640×640 do benchmark contra o letterbox retangular do Ultralytics.

## D5 — Cortes de escopo por prazo
**Data:** 18/11/2026

- **Fora do escopo:** destilação m→n e autonomia com power bank (ambos opcionais na proposta).
- **Simplificações:**
  - poda em um único nível (30%);
  - resoluções de 416 e 320 avaliadas sem re-treino;
  - INT8 principal em ONNX;
  - nuvem só no Hugging Face Spaces.

## D6 — Treino local na RTX 4060 em vez do Google Colab
**Data:** 19/11/2026

- **Problema:** a proposta previa o treino no Colab. O Colab gratuito (T4) desconecta por inatividade ou tempo, e a cota de GPU é limitada.
- **Evidência:** medimos 2 épocas na RTX 4060: ~20 s por época no `n` e ~45 s por época no `m` (batch 16/8, imgsz 640). O treino completo estimado é de ~3 h para os dois.
- **Decisão:** treinar localmente na RTX 4060 (8 GB). Um notebook do Colab com o mesmo código será entregue para reprodutibilidade.
- **Sanity check:** o `yolo26n` pré-treinado só no COCO tem recall 0,387 e mAP50 0,464 na validação do SARD. Depois de 2 épocas, sobe para recall 0,648 e mAP50 0,684, o que confirma que o pipeline aprende.

## D7 — HERIDAL: avaliar pela escala das pessoas, não por tiling em resolução nativa
**Data:** 19/11/2026

- **Problema:** o tiling (SAHI, blocos de 640 px em resolução nativa, sobreposição de 0,2) foi muito **pior** que a imagem inteira no HERIDAL. No `m`, o mAP50 caiu de 0,348 para 0,087, e a precisão no conf 0,25 ficou em 0,03.
- **Causa: diferença de escala.**
  - No SARD (1920 px, imgsz 640), as pessoas medem ~36 px na foto e **~12 px na entrada do modelo**.
  - Nos blocos nativos do HERIDAL, elas medem ~55 px, de 4 a 5 vezes o tamanho visto no treino. O modelo passa a confundir texturas (pedras, arbustos) com pessoas.
- **Evidência:** a varredura de `imgsz` na imagem inteira (`results/avaliacao_escala_heridal.csv`):

| imgsz | n: mAP50 | n: recall@0,25 | m: mAP50 | m: recall@0,25 |
|---|---|---|---|---|
| 640 | 0,150 | 0,246 | 0,348 | 0,404 |
| 960 | 0,306 | 0,445 | 0,484 | 0,552 |
| 1280 | 0,386 | 0,567 | 0,514 | 0,608 |
| 1600 | 0,404 | 0,620 | 0,500 | 0,626 |

- **Decisão:**
  - A avaliação de generalização no HERIDAL reporta **imgsz 640**, o mesmo protocolo do SARD, e **imgsz 1280**, com as pessoas em escala próxima à do treino.
  - O tiling nativo fica documentado como um resultado negativo.
- **Implicação prática para o drone:** a resolução de entrada tem de ser escolhida pela **altura de voo** (tamanho aparente da pessoa), não fixada. Isso conversa diretamente com a otimização de redução de resolução (640 → 416 → 320).

## D8 — INT8: manter a decodificação da cabeça em FP32
**Data:** 19/11/2026

- **Problema:** com a quantização estática INT8 do grafo inteiro (onnxruntime, QDQ, calibração MinMax com 200 imagens de treino), o mAP foi **0,000** em todas as resoluções.
- **Causa:** a saída do YOLO concatena num único tensor as coordenadas das caixas (0 a imgsz) e os scores (0 a 1). Com uma escala única de 8 bits (~2,5 px por nível em 640), todos os scores são arredondados para zero.
- **Decisão:** excluir da quantização os 19 nós de decodificação da cabeça (`/model.23/` fora de `cv2`/`cv3`: Reshape, Concat, Sigmoid, Sub, Add, Div, Mul). **Todas as convoluções, inclusive as da cabeça, continuam INT8.** A opção `--quantize-head` em `scripts/make_variants.py` reproduz a falha.
- **Resultado no SARD (teste), yolo26n:**

| imgsz | FP32 mAP50 | INT8 mAP50 | FP32 recall@0,25 | INT8 recall@0,25 | Tamanho FP32 → INT8 |
|---|---|---|---|---|---|
| 640 | 0,725 | 0,692 | 0,696 | 0,669 | 9,4 → 2,9 MB |
| 416 | 0,533 | 0,503 | 0,508 | 0,485 | 9,3 → 2,9 MB |
| 320 | 0,386 | 0,371 | 0,388 | 0,376 | 9,3 → 2,9 MB |

- **Observação:** o ONNX FP32 640 (mAP50 0,725) difere ligeiramente do `.pt` (0,720) porque o ONNX tem entrada fixa 640×640 (letterbox quadrado), enquanto o `.pt` usa letterbox retangular.

## D9 — Resolução: reduzir derruba o recall; treinar em 1024 o eleva
**Data:** 19/11/2026

- **Redução de resolução (modelo treinado em 640, avaliado em resoluções menores, sem re-treino):**

| yolo26n, ONNX FP32 | 640 | 416 | 320 |
|---|---|---|---|
| SARD mAP50 | 0,725 | 0,533 | 0,386 |
| SARD recall@0,25 | 0,696 | 0,508 | 0,388 |
| HERIDAL mAP50 | 0,168 | 0,024 | 0,004 |
| GFLOPs | 6,03 | 2,52 | 1,48 |

- **Interpretação:** as pessoas no SARD têm ~12 px na entrada de 640. Em 320, ficam com ~6 px, abaixo do que a rede consegue resolver. Em busca e resgate, onde o recall é prioritário, a redução de resolução é a otimização **mais cara em qualidade**, apesar de ser a mais barata em GFLOPs.
- **Experimento adicional:** treinar o `n` em **1024** (batch 8, 44 épocas, melhor época 14).

| Teste SARD (conf 0,25) | mAP50 | mAP50-95 | Precisão | Recall | GFLOPs |
|---|---|---|---|---|---|
| yolo26n @640 | 0,720 | 0,287 | 0,760 | 0,681 | 6,0 |
| **yolo26n @1024** | **0,771** | 0,339 | **0,825** | 0,709 | 15,9 |
| yolo26m @640 | 0,737 | 0,370 | 0,788 | 0,713 | 75,0 |

- **Conclusão:** o `n` em 1024 iguala o recall do `m` em 640 e supera o seu mAP50, com **~5× menos GFLOPs**. Para objetos pequenos, a resolução de entrada rende mais do que a capacidade do modelo.
- **HERIDAL, `n` treinado em 1024:** mAP50 de 0,279 em 1024, 0,389 em 1280 e 0,441 em 1600. O `n` treinado em 640 fazia 0,404 em 1600.

## D10 — Poda estruturada: obstáculos técnicos e soluções
**Data:** 19/11/2026

**Tipo de poda:** ESTRUTURADA. Canais inteiros são removidos pelo critério da norma L2 dos pesos, com a biblioteca Torch-Pruning 1.6 (DepGraph), na mesma fração em todas as camadas podáveis. A poda não estruturada (zerar pesos isolados) foi descartada porque não reduz tamanho nem latência em CPU/NCNN sem suporte a esparsidade.

**Obstáculos encontrados no YOLO26 e as soluções:**
1. **Blocos C3k2/C2f:** usam conv + `.split()`, e uma das metades é reutilizada pela soma residual do Bottleneck, o que causa `IndexError` no DepGraph.
   - Solução: `sar_modules.C2fV2` troca a conv dividida por duas convs (`cv0`, `cv1`), com os pesos copiados de cada metade. É a mesma ideia do exemplo oficial de YOLOv8 do Torch-Pruning.
   - Verificado: a diferença máxima na saída do modelo é **0,0**.
2. **Camadas com atenção** (10 = C2PSA; 22 = C3k2 com PSABlock): o `qkv.view().split()` divide no eixo das cabeças e o DepGraph o confunde com uma divisão de canais. A opção `customized_pruners` não isolou o interior.
   - Solução: uma conv "fantasma" 1×1 substitui a camada durante a análise. Os pesos dela codificam o índice de cada canal de entrada, e depois da poda o mesmo corte é aplicado à `cv1` da camada real.
   - Essas camadas e a cabeça Detect não são podadas por dentro.
3. **`round_to=8` (e `4`):** arredondar o nº de canais cortava 50% das camadas de 8–16 canais. Solução: `round_to=None`.
4. **Controle:** com poda de 0%, o mAP do modelo processado é **idêntico** ao original (0,8156 = 0,8156 em 40 imagens), o que valida o pipeline.

**Resultado da poda de 30% (camada 0, atenção e cabeça protegidas):**
- 2,534 M → 1,755 M parâmetros (−30,7%); 6,03 → 3,98 GFLOPs (−33,9%).
- **Sem fine-tuning, o mAP cai a 0**, mesmo com apenas 10% de poda. A análise grupo a grupo mostrou que cada corte isolado é leve (exceto `model.16.cv2`, a saída P3, que é a escala de objetos pequenos: detecções 173 → 76), mas os cortes se acumulam até o colapso. O modelo nano tem pouca redundância.
- Portanto, o fine-tuning (50 épocas, lr0 = 0,002) é obrigatório. O resultado está pendente (ver D11).

## D11 — Resultados da Fase 3 (otimizações isoladas e combinadas) — desktop
**Data:** 19/11/2026

Qualidade: `results/avaliacao_variantes.csv` (ONNX na CPU, conf 0,25). Velocidade: `results/bench_desktop_cpu.csv` (Ryzen 5 3400G, onnxruntime, 4 threads, 3 repetições de 100 inferências; desvio-padrão ≤ 1,4 ms).

| Variante | MB | Latência CPU (ms) | Recall SARD | Recall HERIDAL (no imgsz da variante) |
|---|---|---|---|---|
| n 640 FP32 (base) | 9,4 | 43,4 | 0,696 | 0,276 |
| n 640 INT8 | 3,0 | 40,4 | 0,669 | 0,252 |
| n poda30 640 FP32 | 6,4 | 34,4 | 0,622 | 0,116 |
| n poda30 640 INT8 | 2,2 | 34,7 | 0,563 | 0,113 |
| n 416 FP32 | 9,3 | 18,1 | 0,508 | 0,074 |
| n poda30 416 INT8 | 2,1 | 15,6 | 0,395 | 0,021 |
| n 320 FP32 | 9,3 | 11,1 | 0,388 | 0,018 |
| n treinado 1024, FP32 | 9,6 | 126,3 | **0,738** | 0,392 |
| n treinado 1024, INT8 | 3,2 | 107,3 | 0,726 | 0,365 |
| m 640 FP32 | 77,9 | 401,3 | 0,713 | **0,430** |
| m 640 INT8 | 20,4 | 346,5 | 0,650 | 0,371 |

**Achados:**
1. **INT8 no x86 quase não acelera** (−7% no n 640; −15% no n 1024). O Ryzen 3400G (Zen+) não tem instruções VNNI de produto escalar em 8 bits. O ganho de INT8 está no tamanho (~3×) e na RAM. A velocidade em INT8 **precisa ser medida no ARM** (Orange Pi), que tem outro conjunto de instruções.
2. **A poda de 30% acelera de verdade** (−21% de latência no CPU) e quase recupera o mAP50 na **validação** (0,796 contra 0,800), mas perde no **teste** (recall 0,696 → 0,622) e **generaliza muito pior para o HERIDAL** (0,276 → 0,116). A rede podada se especializou no domínio do SARD durante o fine-tuning.
3. **As combinações se acumulam:** cada otimização soma a sua perda de recall. Poda + INT8 + 416 fica em recall 0,395.
4. **Resolução continua sendo a alavanca dominante**, nos dois sentidos: 320 é 4× mais rápido, mas o recall cai à metade; o `n` treinado em 1024 é o mais preciso no SARD e 3,2× mais rápido que o `m`.

**RTX 4060** (`results/bench_gpu.csv`, PyTorch, batch 1, 3 × 1000 inferências): todas as variantes ficam entre **15 e 19 ms**, entre 53 e 65 FPS, porque com batch 1 o tempo é dominado por overhead de Python e de lançamento de kernels. O FP16 é ~10% *mais lento* que o FP32 pelo mesmo motivo.
- **Ressalva sobre energia na 4060:** a potência "ociosa" medida (~55 W) é alta. A GPU continua em estado de alto clock alguns segundos depois do aquecimento, então o valor "incremental" (de 50 a 540 mJ por inferência) subestima o custo real. O valor "total" (de 0,94 a 1,47 J por inferência) inclui todo o consumo da placa. Próximo passo: medir o ocioso depois de ≥ 30 s de repouso.

## D12 — RTX 4060: PyTorch × TensorRT (referência local)
**Data:** 19/11/2026

`results/bench_gpu.csv`: batch 1; entrada pré-processada já na GPU; 3 repetições de 1000 inferências; desvio-padrão ≤ 0,4 ms. Os dois runtimes passam pelo mesmo `AutoBackend` do Ultralytics: PyTorch 2.15 com conv+BN fundidos e TensorRT 11.5. A energia vem das amostras de potência do NVML (~50 Hz).

| Modelo | PyTorch FP32 (ms) | TRT FP32 (ms) | **TRT FP16 (ms)** | TRT FP16 (FPS) | TRT FP16 (mJ/inf, incremental) |
|---|---|---|---|---|---|
| n 640 | 9,90 | 1,57 | **0,89** | 1125 | 12 |
| n poda30 640 | 10,66 | 1,42 | 0,96 | 1042 | 14 |
| n 1024 | 9,73 | 3,11 | 1,58 | 633 | 36 |
| m 640 | 11,01 | 8,07 | 2,94 | 340 | 106 |

**Achados:**
1. **No PyTorch eager, com batch 1, o tempo é dominado por overhead** (~10 ms para qualquer modelo, do `n` ao `m`). O TensorRT funde camadas e escolhe kernels para esta GPU: o `n` fica **11× mais rápido** em FP32 e **~11×** em FP16 em relação ao PyTorch FP16.
2. **O TRT FP16 usa os Tensor Cores:** o `m` acelera 2,7× em relação ao TRT FP32. A qualidade se mantém (teste SARD, n 640: mAP50 0,724 em FP32 contra 0,717 em FP16, recall idêntico de 0,696).
3. **A poda não acelera na GPU em FP16** (0,96 contra 0,89 ms) e acelera só 10% em FP32. Com `round_to=None` (D10), a poda deixa números de canais irregulares, que não são múltiplos de 8, e os Tensor Cores ficam subutilizados. Na CPU, a mesma poda deu −21% de latência (D11). **O benefício de uma otimização depende do hardware.**
4. **Energia:** a potência ociosa da placa é ~52 W mesmo depois de 30 s de repouso. É o consumo real desta placa neste sistema, com o monitor ligado. Por isso:
   - o valor **incremental** (carga − repouso) é o custo atribuível à inferência: **12 mJ** no `n` TRT FP16, contra 73 mJ no PyTorch FP16;
   - o valor **total** (de 59 a 1070 mJ) inclui o consumo-base da placa e, num cenário de inferência contínua, depende mais do tempo por inferência do que do modelo.
- **Os `.engine` não são portáveis** (só valem nesta GPU e nesta versão do TensorRT) e ocupam de 56 a 249 MB porque embutem os kernels compilados. Não representam o tamanho do modelo e não vão para o git.

## D13 — NCNN INT8 (formato da borda): o método de calibração decide
**Data:** 19/11/2026

- **Ferramentas:** `ncnn2table` e `ncnn2int8` oficiais, compiladas do código-fonte do NCNN (commit `2b40bae`, 19/11/2026) em `tools/ncnn-src`. A calibração usa as mesmas 200 imagens de treino do ONNX INT8 (seed 0).
- **Problema:** com o método padrão (**KL**), o `n` 640 caiu de recall@0,25 0,696 para **0,473** (mAP50 0,725 → 0,626). A precisão *subiu* (0,76 → 0,83), sinal de que as confianças foram comprimidas para baixo do limiar.
- **Testes** (teste SARD, n 640):

| Calibração NCNN INT8 | Camadas INT8 | mAP50 | Recall@0,25 |
|---|---|---|---|
| KL (padrão) | 102 | 0,626 | 0,473 |
| KL, 6 convs finais da cabeça em FP32 | 96 | 0,624 | 0,464 |
| KL, cabeça + atenção em FP32 | 86 | 0,629 | 0,462 |
| **ACIQ** | 102 | **0,713** | **0,692** |
| ACIQ, cabeça em FP32 | 96 | 0,707 | 0,684 |

- **Causa:** o KL escolhe o limite de corte de cada ativação minimizando a divergência entre os histogramas, e corta as caudas. Neste modelo, as caudas carregam informação: objetos pequenos e raros produzem ativações altas e raras. O ACIQ estima o corte analiticamente a partir da distribuição e preserva mais da faixa. Excluir camadas da quantização não resolveu, então o problema estava nos limites de corte, não em camadas específicas.
- **Decisão:** usar NCNN INT8 com **ACIQ** em todas as variantes (`scripts/make_ncnn_int8.py`).
- **Resultado** (NCNN FP32 → NCNN INT8, recall@0,25 no SARD):

| Variante | SARD | HERIDAL | Tamanho do .bin |
|---|---|---|---|
| n 640 | 0,696 → 0,692 | 0,276 → 0,261 | 9,2 → 2,4 MB |
| n 416 | 0,508 → 0,496 | 0,074 → 0,071 | 9,2 → 2,4 MB |
| n 320 | 0,388 → 0,367 | 0,018 → 0,018 | 9,1 → 2,4 MB |
| n poda30 640 | 0,622 → 0,574 | 0,116 → 0,095 | 6,2 → 1,7 MB |
| n treinado 1024 | 0,738 → 0,698 | 0,392 → 0,318 | 9,4 → 2,6 MB |

- O NCNN INT8 com ACIQ perde **menos** que o ONNX INT8 no n 640 (recall de 0,692 contra 0,669).
- O modelo podado e o de 1024 sofrem mais com o INT8. A rede podada tem menos redundância para absorver o erro de quantização (mesma tendência do D11).

## D14 — Resolução reduzida: treinar nativamente em 416/320 (revisa a simplificação do D5)
**Data:** 19/11/2026

- **Motivação:** no D9, o modelo treinado em 640 foi apenas *avaliado* em 416/320. Isso penaliza a otimização de resolução, porque a rede nunca viu objetos naquela escala. Treinamos o `n` nativamente em 416 (60 épocas, 18 min) e em 320 (24 min), com os mesmos hiperparâmetros.
- **Resultado** (teste SARD, conf 0,25; ONNX FP32; latência no Ryzen com 4 threads):

| imgsz | Treinado em 640, avaliado em s | **Treinado em s** | Latência CPU |
|---|---|---|---|
| 640 | recall 0,696, mAP50 0,725 | n/a (é o próprio base) | 43,4 ms |
| 416 | recall 0,508, mAP50 0,533 | **recall 0,610, mAP50 0,636** | 17,9 ms |
| 320 | recall 0,388, mAP50 0,386 | **recall 0,458, mAP50 0,464** | 10,8 ms |

- **Conclusão:** treinar na resolução de destino **recupera cerca de 1/3 da perda** (416: +10 pontos de recall; 320: +7), sem custo na inferência, porque a arquitetura e a latência são as mesmas. Ainda assim, ficam bem abaixo do 640: a perda principal é física (pessoas de ~6–8 px na entrada), não um artefato do método. **A comparação final de resolução usa os modelos treinados nativamente.**
- **INT8 sobre os modelos nativos:** a perda é maior que no 640. Em 416, o recall cai de 0,610 para 0,570 no NCNN INT8 e para 0,536 no ONNX INT8. Com menos pixels por pessoa, sobra menos margem para o erro de quantização.
- **HERIDAL:** continua inviável nessas resoluções (recall ≤ 0,10), o que é esperado pela escala (D7).

## D16 — Energia na borda: medição com ESP32 + INA219 fora do escopo
**Data:** 25/11/2026

- **Decisão:** por orientação do professor, a medição de energia da Orange Pi com ESP32 + INA219 não será feita.
- **Consequência:** a energia por inferência fica medida só na RTX 4060, pelo NVML (D12). Na borda, o benchmark mede latência, FPS, RAM, CPU e temperatura. A tabela final não tem coluna de energia para a Orange Pi.
- Os arquivos de `edge/energia/` (firmware do ESP32, logger e `calc_energia.py`) ficam no repositório, sem uso.

## D17 — HERIDAL descartado
**Data:** 26/11/2026

- **Decisão:** por decisão do orientador, o HERIDAL sai do trabalho. Não será mais usado como teste de generalização, nem na tabela final, nem no relatório.
- **Consequência:** a avaliação de qualidade fica só no teste do SARD (160 imagens, 526 pessoas). Os resultados já medidos no HERIDAL (D7, D11, D13, D14) ficam no repositório apenas como registro.

## D18 — Nuvem no Hugging Face Spaces com ZeroGPU (Gradio)
**Data:** 29/11/2026

- **Problema:** desde julho de 2026, contas gratuitas do Hugging Face não criam Spaces Docker nem Gradio em CPU basic (pede PRO ou créditos). Na conta `pllsg96` só aparece o ZeroGPU como hardware gratuito.
- **Decisão:** manter a nuvem no HF (D5), sem custo, num Space Gradio com ZeroGPU (`hf_space_gradio/`). O endpoint `detect` aceita `device=cpu` (onnxruntime na CPU do host, mesmo pipeline do benchmark) e `device=gpu` (Ultralytics/PyTorch numa GPU alocada pelo ZeroGPU a cada chamada).
- **Consequências para o relatório:**
  - a nuvem em GPU tem **fila e alocação por chamada**; o tempo `servidor_ms` no modo gpu inclui essa espera, e o `infer_ms` é só a inferência;
  - o modo gpu usa o pré/pós-processamento do Ultralytics (letterbox retangular), não o de `scripts/bench.py`; o modo cpu usa o mesmo do benchmark;
  - a imagem vai em base64 (≈33% maior que o JPEG) e a chamada tem duas etapas HTTP (POST + resultado via SSE), o que entra no tempo de rede;
  - o ZeroGPU tem cota diária de GPU, por isso o modo gpu usa menos imagens (N=30 por repetição).
- **Alternativas descartadas:** HF PRO (pago), Azure for Students (fora do HF), Render free (0,1 CPU).
