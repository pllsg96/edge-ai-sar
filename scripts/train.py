"""Treina o YOLO26 no SARD.

Uso:
    .venv/bin/python scripts/train.py --model n      # modelo pequeno (borda)
    .venv/bin/python scripts/train.py --model m      # modelo médio (nuvem)

O que acontece, em resumo:
  1. Carrega um YOLO26 já pré-treinado no COCO (80 classes de objetos comuns, incluindo "person").
     Não começamos do zero: o modelo já sabe o que são bordas, formas, cores. Isso se chama
     "transfer learning" (aprendizado por transferência).
  2. Mostra a ele as 1.381 imagens de TREINO do SARD, com as caixas das pessoas.
     Para cada imagem, o modelo faz um palpite, compara com a resposta certa (a anotação),
     calcula o erro ("loss") e ajusta seus pesos um pouquinho para errar menos.
  3. Uma passada por todas as imagens de treino = 1 "época". Repetimos até 150 épocas.
  4. Ao fim de cada época, testa nas 330 imagens de VALIDAÇÃO (que ele não usa para aprender)
     e calcula precisão, recall e mAP. É assim que sabemos se ele está realmente aprendendo
     ou só decorando.
  5. Guarda o melhor modelo (best.pt). Se passar 30 épocas sem melhorar, para sozinho.

As 160 imagens de TESTE e o HERIDAL NÃO são usados aqui; ficam guardados para a avaliação final.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]  # pasta do projeto

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["n", "m"], required=True)
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=0, help="0 = padrão (16 no n, 8 no m)")
ap.add_argument("--seed", type=int, default=0, help="semente; repetir com 0, 1, 2 mede a variação do próprio treino")
ap.add_argument("--project", default=str(ROOT / "runs/train"), help="pasta de saída (no Colab: uma pasta do Drive)")
ap.add_argument("--aug", choices=["padrao", "nenhum", "aereo"], default="padrao",
                help="data augmentation: padrao = do Ultralytics; nenhum = desligada; aereo = voltada a imagens aéreas")
args = ap.parse_args()

# Experimento de data augmentation (n640, mesmas sementes). "padrao" mantém os treinos antigos idênticos.
AUG = {
    "padrao": {},
    # tudo desligado: a rede vê sempre as mesmas 1.381 imagens, sem alteração
    "nenhum": dict(hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=0, scale=0, shear=0, perspective=0,
                   flipud=0, fliplr=0, mosaic=0, mixup=0, cutmix=0, copy_paste=0, erasing=0),
    # visão de cima: não existe "para cima" (rotação em qualquer ângulo e flip vertical), altitude varia
    # (escala mais forte) e iluminação varia (sombra, horário: mais variação de brilho e saturação)
    "aereo": dict(degrees=180, flipud=0.5, fliplr=0.5, scale=0.9, hsv_v=0.6, hsv_s=0.8),
}[args.aug]
sufixo = "" if args.aug == "padrao" else f"_aug{args.aug}"

# Pesos iniciais pré-treinados no COCO
model = YOLO(ROOT / f"weights/yolo26{args.model}.pt")

model.train(
    data=str(ROOT / "configs/sard.yaml"),  # onde estão as imagens e anotações
    imgsz=args.imgsz,       # as imagens são redimensionadas para imgsz px no lado maior (padrão 640)
    epochs=args.epochs,     # máximo de épocas
    patience=30,            # para se a validação não melhorar por 30 épocas (early stopping)
    batch=args.batch or (16 if args.model == "n" else 8),  # imagens processadas por vez (limitado pelos 8 GB da GPU)
    seed=args.seed, deterministic=True,     # reprodutibilidade: mesma semente = mesmo resultado
    workers=4,              # processos que carregam imagens do disco em paralelo
    project=args.project,   # onde salvar os resultados
    name=f"yolo26{args.model}_sard_{args.imgsz}" + sufixo + (f"_s{args.seed}" if args.seed else ""),
    exist_ok=False,         # não sobrescreve um treino anterior por acidente
    **AUG,
    # Data augmentation: o Ultralytics aplica por padrão (espelhamento, mosaico, variação de cor
    # e escala). As imagens são alteradas aleatoriamente a cada época, para o modelo não decorar.
)

# Ao terminar, avalia o melhor modelo na validação e imprime as métricas
metrics = model.val(data=str(ROOT / "configs/sard.yaml"), split="val", imgsz=args.imgsz)
print(f"\nFINAL (val) precisão={metrics.box.mp:.3f} recall={metrics.box.mr:.3f} "
      f"mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f}")
