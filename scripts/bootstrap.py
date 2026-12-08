"""Intervalo de confiança por bootstrap sobre as 160 imagens de teste do SARD.

Lê results/preds/<variante>_s<k>.npz (gerados por evaluate.py --save-preds) e, em B reamostragens
das imagens (com reposição), recalcula recall e precisão no limiar 0,25 e o mAP50 de cada variante e
semente. A métrica de cada reamostragem é a MÉDIA ENTRE AS SEMENTES, então o intervalo junta as duas
fontes de incerteza da tabela: o teste pequeno e a semente (esta, pelo número fixo de sementes).
As mesmas reamostragens são usadas em todas as variantes, o que permite intervalos PAREADOS para as
diferenças (ex.: INT8 − FP32): a diferença é real se o intervalo não contém o zero.

Saída: results/bootstrap.csv (variantes) e results/bootstrap_dif.csv (diferenças pareadas).
Uso: .venv/bin/python scripts/bootstrap.py [--B 2000]
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics.utils.metrics import compute_ap

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

P = defaultdict(dict)  # variante -> semente -> dados
for f in sorted((ROOT / "results/preds").glob("*_s[0-9].npz")):
    var, k = re.match(r"(.+)_s(\d)\.npz", f.name).groups()
    d = np.load(f)
    P[var][int(k)] = d
n_img = len(next(iter(next(iter(P.values())).values()))["n_gt_img"])


def metricas(d, w):
    """recall, precisão (conf ≥ limiar) e mAP50 com as imagens pesadas por w (contagem no bootstrap)."""
    tp, conf, img, ngt = d["tp"][:, 0], d["conf"], d["img"], d["n_gt_img"]
    wd = w[img]
    G = (w * ngt).sum()
    s = conf >= a.conf
    tpc = (wd * tp)[s].sum()
    rec, prec = tpc / G, tpc / max(wd[s].sum(), 1e-9)
    o = np.argsort(-conf, kind="stable")
    ctp, cfp = np.cumsum((wd * tp)[o]), np.cumsum((wd * ~tp)[o])
    ap50 = compute_ap(ctp / G, ctp / np.maximum(ctp + cfp, 1e-9))[0]
    return rec, prec, ap50


rng = np.random.default_rng(a.seed)
W = [np.ones(n_img)] + [np.bincount(rng.integers(0, n_img, n_img), minlength=n_img) for _ in range(a.B)]
# R[var][seed] = matriz (B+1, 3); a linha 0 é o teste original (sem reamostrar)
R = {v: {k: np.array([metricas(d, w) for w in W]) for k, d in ss.items()} for v, ss in P.items()}

def media(v, seeds):
    return np.mean([R[v][k] for k in seeds], axis=0)

nomes = ["recall", "precisao", "mAP50"]
rows = []
for v, ss in R.items():
    m = media(v, sorted(ss))
    for j, n in enumerate(nomes):
        lo, hi = np.percentile(m[1:, j], [2.5, 97.5])
        rows.append(dict(variante=v, metrica=n, sementes=len(ss), valor=round(m[0, j], 4),
                         ic95_inf=round(lo, 4), ic95_sup=round(hi, 4)))
pd.DataFrame(rows).to_csv(ROOT / "results/bootstrap.csv", index=False)

PARES = [("n640_int8_minmax", "n640_fp32"), ("n640_int8_pct_c0", "n640_fp32"), ("n640_int8_pct_c0", "n640_int8_minmax"),
         ("n640_ncnn_int8", "n640_fp32"), ("n640_int8_pct_c0", "n640_ncnn_int8"), ("poda30_fp32", "n640_fp32"),
         ("poda30_ncnn_int8", "poda30_fp32"), ("n416_fp32", "n640_fp32"), ("n416_ncnn_int8", "n416_fp32"),
         ("n320_fp32", "n416_fp32"), ("n320_ncnn_int8", "n320_fp32"), ("n1024_fp32", "n640_fp32"),
         ("m640_fp32", "n640_fp32"), ("n1024_fp32", "m640_fp32")]
rows = []
for x, y in PARES:
    if x not in R or y not in R:
        continue
    seeds = sorted(set(R[x]) & set(R[y]))  # só as sementes comuns (o m tem 0–2)
    dif = media(x, seeds) - media(y, seeds)
    for j, n in enumerate(nomes):
        lo, hi = np.percentile(dif[1:, j], [2.5, 97.5])
        rows.append(dict(diferenca=f"{x} − {y}", metrica=n, sementes=len(seeds), valor=round(dif[0, j] * 100, 2),
                         ic95_inf=round(lo * 100, 2), ic95_sup=round(hi * 100, 2), real=not (lo <= 0 <= hi)))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/bootstrap_dif.csv", index=False)
pd.set_option("display.width", 200)
print(pd.read_csv(ROOT / "results/bootstrap.csv").to_string()); print(df.to_string())
