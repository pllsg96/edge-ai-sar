"""Poda ESTRUTURADA (remoção de canais inteiros) + fine-tuning do YOLO26.

O que é: cada camada convolucional tem N "canais" (filtros). A poda estruturada REMOVE os canais
menos importantes (menor norma L2 dos pesos), deixando a rede fisicamente menor e mais rápida
em qualquer hardware, sem precisar de suporte especial a esparsidade.
(Poda NÃO estruturada zeraria pesos individuais: o arquivo e a velocidade quase não mudam em
CPU/NCNN, por isso não é usada aqui.)
Como cortar canais estraga um pouco a rede, fazemos FINE-TUNING (re-treino curto) depois.

Biblioteca: Torch-Pruning (DepGraph), que resolve as dependências entre camadas
(se corto a saída de uma conv, corto a entrada da seguinte, os BatchNorms, as concatenações...).

Camadas NÃO podadas por dentro:
  - a cabeça Detect (as saídas precisam manter 4 coordenadas + nº de classes);
  - as camadas com atenção (YOLO26n: 10 = C2PSA e 22 = C3k2 com PSABlock). O qkv.view().split()
    da atenção divide no eixo das cabeças e o DepGraph o confunde com divisão de canais (IndexError).
    Elas são trocadas por uma conv "fantasma" durante a análise (ver Ghost) e só têm a ENTRADA
    ajustada quando a camada anterior perde canais.

Uso:
  .venv/bin/python scripts/prune.py --weights runs/train/yolo26n_sard_640/weights/best.pt --ratio 0.3 --epochs 50
  .venv/bin/python scripts/prune.py ... --epochs 0      # só poda e mede (sem fine-tuning)
"""
import argparse
from copy import deepcopy
from pathlib import Path

import torch
import torch_pruning as tp
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import C2f, Detect
from ultralytics.nn.modules.block import Attention
from ultralytics.utils.torch_utils import get_flops

import sys
sys.path.insert(0, str(Path(__file__).parent))
from sar_modules import C2fV2

ROOT = Path(__file__).resolve().parents[1]
ENC = 1e-6  # escala da codificação dos índices na conv fantasma (desprezível na importância L2)


class Ghost(torch.nn.Module):
    """Substituta temporária de uma camada com atenção durante a análise do DepGraph.

    Conv 1×1 com os mesmos nº de canais de entrada/saída da camada real. Fica em ignored_layers
    (não perde saídas), mas perde ENTRADAS quando a camada anterior é podada. Seus pesos guardam
    o índice original de cada canal de entrada (w[0, i] = i·ENC); depois da poda lemos quais
    sobreviveram e aplicamos o mesmo corte na conv de entrada (cv1) da camada real."""

    def __init__(self, real):
        super().__init__()
        cin, cout = real.cv1.conv.in_channels, real.cv2.conv.out_channels
        self.proj = torch.nn.Conv2d(cin, cout, 1, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight[0, :, 0, 0] = torch.arange(cin, dtype=torch.float32) * ENC
        self.f, self.i, self.type = real.f, real.i, real.type  # usados pelo forward do DetectionModel
        self.real, self.cin = [real], cin  # em lista: não registra a camada real como submódulo

    def forward(self, x):
        return self.proj(x)

    def kept_indices(self):
        return torch.round(self.proj.weight[0, :, 0, 0] / ENC).long().tolist()


def prune(model: torch.nn.Module, ratio: float, imgsz: int):
    model = deepcopy(model).float().cpu()
    model.train()  # caminho de forward usado no treino (é o que será fine-tunado)
    ghosts, n_v2 = [], 0
    for i, layer in enumerate(model.model):
        if not isinstance(layer, Detect) and any(isinstance(m, Attention) for m in layer.modules()):
            g = Ghost(layer)
            model.model[i] = g
            ghosts.append(g)
        elif isinstance(layer, C2f):
            # C2f/C3k2: conv de entrada + .split() → duas convs (ver sar_modules.C2fV2)
            model.model[i] = C2fV2(layer)
            n_v2 += 1
    print(f"{n_v2} blocos C3k2 convertidos para C2fV2 (duas convs no lugar de conv + split)")
    for p in model.parameters():
        p.requires_grad_(True)
    # cabeça, fantasmas e a 1ª conv (16 canais, extrai bordas/cores: a mais sensível à poda)
    ignored = [l for l in model.model if isinstance(l, Detect)] + [g.proj for g in ghosts] + [model.model[0]]
    print("camadas com atenção (só a entrada é ajustada):",
          [f"{g.i}:{type(g.real[0]).__name__}" for g in ghosts])

    example = torch.randn(1, 3, imgsz, imgsz)
    pruner = tp.pruner.MagnitudePruner(
        model, example,
        importance=tp.importance.MagnitudeImportance(p=2),
        pruning_ratio=ratio,       # fração de canais removidos em cada camada podável
        ignored_layers=ignored,
        round_to=None,             # sem arredondar: round_to=8 ou 4 cortava 50% das camadas pequenas (8–16 canais)
    )
    pruner.step()

    for g in ghosts:  # devolve as camadas reais, cortando as entradas que a anterior perdeu
        real, kept = g.real[0], g.kept_indices()
        removed = sorted(set(range(g.cin)) - set(kept))
        if removed:
            tp.prune_conv_in_channels(real.cv1.conv, removed)
        model.model[g.i] = real
        print(f"  camada {g.i}: entrada {g.cin} -> {len(kept)} canais")

    with torch.no_grad():  # sanidade: o modelo podado roda de ponta a ponta
        model.eval()(example)
    return model


class PrunedTrainer(DetectionTrainer):
    """Trainer do Ultralytics que usa o modelo podado em vez de reconstruí-lo a partir do YAML."""
    pruned_model = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        return PrunedTrainer.pruned_model


def main(a):
    y = YOLO(a.weights)
    base = y.model
    n0 = sum(p.numel() for p in base.parameters())
    g0 = get_flops(base, a.imgsz)

    pm = prune(base, a.ratio, a.imgsz)
    n1 = sum(p.numel() for p in pm.parameters())
    g1 = get_flops(pm, a.imgsz)
    print(f"\nPODA {a.ratio:.0%}: parâmetros {n0/1e6:.3f}M -> {n1/1e6:.3f}M ({1-n1/n0:.1%} a menos) | "
          f"GFLOPs {g0:.2f} -> {g1:.2f} ({1-g1/g0:.1%} a menos)\n")

    name = f"{Path(a.weights).parents[1].name}_poda{int(a.ratio*100)}"
    out_dir = ROOT / "runs/prune"
    out_dir.mkdir(parents=True, exist_ok=True)

    # modelo podado SEM fine-tuning (mede a perda causada só pela poda)
    ck = {"model": deepcopy(pm).half().eval(), "train_args": y.ckpt.get("train_args", {}), "epoch": -1}
    torch.save(ck, out_dir / f"{name}_sem_ft.pt")
    print("salvo:", out_dir / f"{name}_sem_ft.pt")

    if a.epochs > 0:
        PrunedTrainer.pruned_model = pm
        y2 = YOLO(a.weights)
        y2.train(
            trainer=PrunedTrainer,
            data=str(ROOT / "configs/sard.yaml"), imgsz=a.imgsz, epochs=a.epochs, patience=a.epochs,
            batch=16, seed=a.seed, deterministic=True, workers=4,
            lr0=a.lr0, warmup_epochs=1,   # LR menor: é ajuste fino, não treino do zero
            project=str(ROOT / "runs/prune"), name=f"{name}_ft", exist_ok=False,
        )
        print("modelo final:", ROOT / f"runs/prune/{name}_ft/weights/best.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=0.002)
    main(ap.parse_args())
