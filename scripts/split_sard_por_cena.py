"""Refaz o split do SARD por blocos contíguos de frames, para evitar vazamento treino→teste.

Motivo (ver docs/decisoes.md, D2): o split aleatório do Roboflow coloca frames vizinhos do mesmo
vídeo em treino e teste (182/198 imagens de teste tinham o frame n±1 no treino).

Método:
  1. Ordena as 1.981 imagens pelo número do frame (gssN).
  2. Agrupa em blocos de BLOCK imagens consecutivas (um bloco ≈ um trecho de voo).
  3. Embaralha os blocos com SEED e os atribui gulosamente a train/val/test até 70/20/10.
  4. Faixa de guarda: descarta frames de val/test a até GAP posições de um frame de treino
     (fronteiras entre blocos de splits diferentes ainda são quase idênticas).
  5. Mede o vazamento residual: distância dHash (256 bits) de cada imagem de val/test
     à imagem mais parecida do treino, antes e depois.

Saídas:
  data/splits/{train,val,test}.txt   nomes dos arquivos de cada split
  data/splits/sard_blocos.csv        arquivo, frame, bloco, split novo, split original Roboflow
  data/splits/vazamento.txt          relatório de vazamento
  data/sard/{images,labels}/{split}  hardlinks para o dataset bruto

Uso:  .venv/bin/python scripts/split_sard_por_cena.py
"""
import argparse
import csv
import os
import random
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

RAW_SPLITS = {"train": "train", "valid": "val", "test": "test"}  # Roboflow -> nosso nome
TARGET = {"train": 0.70, "val": 0.20, "test": 0.10}


def dhash(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L").resize((17, 16)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def leakage(split_of: dict, hashes: dict) -> str:
    train = [k for k, s in split_of.items() if s == "train"]
    T = np.stack([hashes[k] for k in train])
    out = []
    for s in ("val", "test"):
        ks = [k for k, v in split_of.items() if v == s]
        d = np.array([(T != hashes[k]).sum(1).min() for k in ks])
        out.append(f"{s:5s} n={len(ks):4d}  dist. mín. ao treino: mediana={np.median(d):5.1f}  "
                   f"≤10 bits={np.mean(d <= 10):6.1%}  ≤20 bits={np.mean(d <= 20):6.1%}")
    return "\n".join(out)


def main(raw: Path, dst: Path, splits_dir: Path, block: int, seed: int, gap: int) -> None:
    items = []  # (frame, raw_split, filename)
    for rs in RAW_SPLITS:
        for f in os.listdir(raw / rs / "images"):
            items.append((int(re.match(r"gss(\d+)", f).group(1)), rs, f))
    items.sort()
    assert len({n for n, _, _ in items}) == len(items), "números de frame repetidos"

    hashes = {f: dhash(raw / rs / "images" / f) for _, rs, f in items}
    orig_split = {f: RAW_SPLITS[rs] for _, rs, f in items}

    blocks = [items[i:i + block] for i in range(0, len(items), block)]
    order = list(range(len(blocks)))
    random.Random(seed).shuffle(order)

    N = len(items)
    count = {s: 0 for s in TARGET}
    block_split = {}
    for b in order:
        # vai para o split mais distante da sua meta (proporcionalmente)
        s = min(TARGET, key=lambda k: count[k] / (TARGET[k] * N))
        block_split[b] = s
        count[s] += len(blocks[b])

    seq = [block_split[b] for b, blk in enumerate(blocks) for _ in blk]
    flat = [(b, it) for b, blk in enumerate(blocks) for it in blk]
    new_split = {}
    rows = []
    dropped = 0
    for i, (b, (n, rs, f)) in enumerate(flat):
        s = seq[i]
        if s != "train" and "train" in seq[max(0, i - gap): i + gap + 1]:
            s = "descartado"
            dropped += 1
            count[seq[i]] -= 1
        new_split[f] = s
        rows.append((f, n, b, s, RAW_SPLITS[rs]))

    # ---- salva listas e CSV
    splits_dir.mkdir(parents=True, exist_ok=True)
    for s in TARGET:
        (splits_dir / f"{s}.txt").write_text("\n".join(f for f, *_ in rows if new_split[f] == s) + "\n")
    with open(splits_dir / "sard_blocos.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arquivo", "frame", "bloco", "split", "split_roboflow"])
        w.writerows(rows)

    # ---- relatório
    def boxes(s):
        tot = 0
        for f, v in new_split.items():
            if v == s:
                rs = next(k for k, val in RAW_SPLITS.items() if val == orig_split[f])
                tot += sum(1 for l in open(raw / rs / "labels" / (Path(f).stem + ".txt")) if l.strip())
        return tot

    rep = [f"seed={seed} bloco={block} frames  -> {len(blocks)} blocos; guarda={gap} frames -> {dropped} descartados",
           "Tamanhos: " + ", ".join(f"{s}={count[s]} ({count[s] / N:.1%}, {boxes(s)} pessoas)" for s in TARGET),
           "", "ANTES (split aleatório Roboflow):", leakage(orig_split, hashes),
           "", "DEPOIS (split por blocos):", leakage(new_split, hashes)]
    report = "\n".join(rep)
    (splits_dir / "vazamento.txt").write_text(report + "\n")
    print(report)

    # ---- materializa data/sard com hardlinks
    for sub in ("images", "labels"):
        if (dst / sub).exists():
            shutil.rmtree(dst / sub)
    for f, n, b, s, _ in rows:
        if s == "descartado":
            continue
        rs = next(k for k, v in RAW_SPLITS.items() if v == orig_split[f])
        for sub, name in (("images", f), ("labels", Path(f).stem + ".txt")):
            out = dst / sub / s / name
            out.parent.mkdir(parents=True, exist_ok=True)
            os.link(raw / rs / sub / name, out)
    print(f"\ndataset materializado em {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw/sard/sard_yolo_v1"))
    ap.add_argument("--dst", type=Path, default=Path("data/sard"))
    ap.add_argument("--splits", type=Path, default=Path("data/splits"))
    ap.add_argument("--block", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gap", type=int, default=5)
    a = ap.parse_args()
    main(a.raw, a.dst, a.splits, a.block, a.seed, a.gap)
