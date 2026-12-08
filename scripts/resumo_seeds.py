"""Resume results/avaliacao_seeds.csv: média ± desvio-padrão entre as sementes (0, 1, 2).

A coluna obs tem o formato "seed=K|configuração". Para cada (configuração, dataset) mostra
mAP50, mAP50-95 e P/R/F1 no limiar fixo de 0,25, com média ± desvio (ddof=1) e o nº de sementes.
Saída: tela + results/resumo_seeds.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results/avaliacao_seeds.csv")
df[["seed", "config"]] = df["obs"].str.extract(r"seed=(\d+)\|(.*)")
df = df.drop_duplicates(["seed", "config", "dataset"], keep="last")  # se algo foi reavaliado
cols = ["mAP50", "mAP50_95", "P_conf", "R_conf", "F1_conf"]
g = df.groupby(["config", "dataset"], sort=False)[cols]
res = g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).fillna(0).round(3).astype(str)
res["n_seeds"] = g.size()
res.to_csv(ROOT / "results/resumo_seeds.csv")
pd.set_option("display.width", 200)
print(res.to_string())
