"""Gera as figuras do README a partir dos CSVs de results/.

Uso: .venv/bin/python scripts/gerar_figuras.py
Saída: results/figuras/*.png

Qualidade, augmentation, calibração, bootstrap e nuvem são lidos dos CSVs.
Os tempos de ponta a ponta da borda vêm da Tabela 16 do relatório final
(docs/Relatorio_final_EdgeAI_SAR.pdf), que por sua vez resume
results/tempos_orangepi.csv, bench_orangepi_faixa.csv e orangepi_tempos_calib.csv.
"""
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"
OUT = R / "figuras"
OUT.mkdir(exist_ok=True)

# Paleta categórica em ordem fixa (azul, laranja, verde-água) e tinta neutra
AZUL, LARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2, GRADE = "#0b0b0b", "#52514e", "#e4e3de"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRADE,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def media_dp(s):
    m, d = str(s).split("±")
    return float(m), float(d)


def salvar(fig, nome):
    fig.savefig(OUT / nome, facecolor="white")
    plt.close(fig)
    print("ok", OUT / nome)


# 1. Recall das variantes (média ± dp entre sementes)
seeds = pd.read_csv(R / "resumo_seeds.csv")
rotulos = {
    "m640 fp32": "m 640 FP32", "n1024 fp32": "n 1024 FP32",
    "n1024 int8 onnx": "n 1024 INT8 ONNX", "n640 fp32": "n 640 FP32",
    "n640 int8 onnx": "n 640 INT8 ONNX (MinMax)", "n640 ncnn int8": "n 640 INT8 NCNN",
    "m640 int8 onnx": "m 640 INT8 ONNX", "poda30 fp32": "n 640 poda 30%",
    "n416 nativo fp32": "n 416 nativo", "n320 nativo fp32": "n 320 nativo",
}
d = seeds[seeds.config.isin(rotulos)].copy()
d[["r", "dp"]] = d.R_conf.apply(lambda s: pd.Series(media_dp(s)))
calib = pd.read_csv(R / "resumo_calib.csv").set_index("tag")
r, dp = media_dp(calib.loc["pct_c0", "R_conf"])
d = pd.concat([d, pd.DataFrame([{"config": "rec", "r": r, "dp": dp}])])
rotulos["rec"] = "n 640 INT8 ONNX (percentil + 1ª conv FP32)"
d = d.sort_values("r")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
cores = [LARANJA if c == "rec" else AZUL for c in d.config]
ax.barh([rotulos[c] for c in d.config], d.r, xerr=d.dp, color=cores, height=0.6,
        error_kw={"ecolor": TINTA2, "elinewidth": 1, "capsize": 2})
for y, (v, e) in enumerate(zip(d.r, d.dp)):
    ax.text(v + e + 0.008, y, f"{v:.3f}".replace(".", ","), va="center", fontsize=8, color=TINTA)
ax.set_xlim(0.4, 0.8)
ax.set_xlabel("Recall no teste do SARD (média ± desvio entre sementes)")
ax.grid(axis="y", visible=False)
ax.set_title("Qualidade das variantes (laranja = recomendada para a borda)", loc="left", fontsize=10)
salvar(fig, "recall_variantes.png")

# 2. Recall × FPS de ponta a ponta: borda × nuvem (Tabela 16 e bench_nuvem_hf_resumo.csv)
borda = [  # rótulo, recall médio, FPS ponta a ponta na Orange Pi
    ("n 640 INT8 ONNX (recomendado)", 0.673, 2.26),
    ("n 640 INT8 ONNX MinMax", 0.655, 2.40),
    ("n 640 FP32 NCNN", 0.687, 1.83),
    ("n 640 FP32 ONNX", 0.687, 1.48),
    ("n 416 nativo NCNN", 0.588, 3.86),
    ("n 320 nativo NCNN", 0.495, 5.57),
    ("n 1024 INT8 ONNX", 0.706, 1.00),
    ("m 640 INT8 ONNX", 0.674, 0.38),
    ("n 640 INT8 NCNN", 0.649, 1.93),
    ("n 1024 FP32 NCNN", 0.717, 0.72),
    ("m 640 FP32 ONNX", 0.730, 0.19),
]


def pareto(pontos):
    """Pontos não dominados (maior recall e maior FPS), do mais rápido ao mais lento."""
    fr, melhor = [], -1
    for rot, rc, fps in sorted(pontos, key=lambda p: -p[2]):
        if rc > melhor:
            fr.append((rot, rc, fps))
            melhor = rc
    return fr


fronteira = pareto(borda)

nuv = pd.read_csv(R / "bench_nuvem_hf_resumo.csv")
rec_nuvem = {"m640": media_dp(seeds.set_index("config").loc["m640 fp32", "R_conf"])[0],
             "n640": media_dp(seeds.set_index("config").loc["n640 fp32", "R_conf"])[0],
             "m1024": 0.757}
# deslocamento dos rótulos que se sobreporiam
DESLOC = {"n 640 FP32 ONNX": ((0, -13), "center"), "n 640 FP32 NCNN": ((4, 6), "left"),
          "n 320 nativo NCNN": ((-6, -3), "right"), "nuvem: m 640 CPU": ((0, 8), "center"),
          "nuvem: m 640 GPU": ((6, -3), "left")}
DESLOC.update({"n 640 INT8 NCNN": ((-6, -10), "right"), "n 1024 FP32 NCNN": ((-6, -12), "right"),
               "m 640 FP32 ONNX": ((4, -13), "left"), "n 640 INT8 ONNX MinMax": ((6, -8), "left")})
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot([f[2] for f in fronteira], [f[1] for f in fronteira], color=LARANJA, linewidth=2,
        linestyle="--", zorder=2, label="Fronteira de Pareto da borda")
for rot, rc, fps in borda:
    dest = "recomendado" in rot
    na_fronteira = any(rot == f[0] for f in fronteira)
    ax.scatter(fps, rc, s=90 if dest else 40, color=LARANJA if dest else AZUL,
               alpha=1 if na_fronteira else 0.45, edgecolor="white", linewidth=1.5, zorder=3)
    off, ha = DESLOC.get(rot, ((6, -3), "left"))
    ax.annotate(rot, (fps, rc), xytext=off, textcoords="offset points", fontsize=7.5, color=TINTA, ha=ha)
for _, row in nuv.iterrows():
    fps = 1000 / row.e2e_ms
    ax.scatter(fps, rec_nuvem[row.modelo], s=40, marker="s", color=AQUA,
               edgecolor="white", linewidth=1.5, zorder=3)
    rot = f"nuvem: {row.modelo[0]} {row.modelo[1:]} {row.device.upper()}"
    off, ha = DESLOC.get(rot, ((6, -3), "left"))
    ax.annotate(rot, (fps, rec_nuvem[row.modelo]), xytext=off, textcoords="offset points",
                fontsize=7.5, color=TINTA, ha=ha)
ax.scatter([], [], color=AZUL, label="Borda (Orange Pi Zero 3)")
ax.scatter([], [], color=AQUA, marker="s", label="Nuvem (HF ZeroGPU, chamada da placa)")
ax.set_xscale("log")
ax.set_xticks([0.2, 0.3, 0.5, 1, 2, 3, 5])
ax.set_xticklabels(["0,2", "0,3", "0,5", "1", "2", "3", "5"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(0.15, 9)
ax.set_xlabel("FPS de ponta a ponta (escala log)")
ax.set_ylabel("Recall médio no SARD")
ax.legend(loc="upper right", fontsize=8)
ax.set_title("Fronteira de Pareto: recall × FPS de ponta a ponta (pontos claros são dominados)", loc="left", fontsize=10)
ax.set_ylim(0.47, 0.78)
salvar(fig, "pareto_recall_fps.png")

# 3. Nuvem: onde vai o tempo (servidor × rede + fila), com a borda para comparar
nuv = nuv.sort_values("e2e_ms")
rot = [f"nuvem {m[0]} {m[1:]} {dv.upper()}" for m, dv in zip(nuv.modelo, nuv.device)]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(rot, nuv.servidor_ms, color=AZUL, height=0.6, label="Servidor (decodificação, inferência, pós)")
ax.barh(rot, nuv.rede_fila_ms, left=nuv.servidor_ms, color=AQUA, height=0.6,
        label="Rede + fila", edgecolor="white", linewidth=2)
ax.barh(["borda n 640 INT8 ONNX (recomendado)"], [442], color=LARANJA, height=0.6,
        label="Borda: ponta a ponta na placa")
for y, v in enumerate(list(nuv.e2e_ms) + [442]):
    ax.text(v + 25, y, f"{v:,.0f} ms".replace(",", "."), va="center", fontsize=8, color=TINTA)
ax.set_xlabel("Tempo de ponta a ponta por imagem (ms)")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, 2500)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, fontsize=8)
ax.set_title("Na nuvem, a rede domina o tempo", loc="left", fontsize=10)
salvar(fig, "nuvem_tempo.png")

# 4. Bootstrap: diferenças pareadas de recall com IC 95%
b = pd.read_csv(R / "bootstrap_dif.csv")
b = b[b.metrica == "recall"].iloc[::-1]
nomes = {"n640_int8_minmax": "INT8 MinMax", "n640_int8_pct_c0": "INT8 pct+conv1",
         "n640_ncnn_int8": "INT8 NCNN", "n640_fp32": "n 640", "poda30_fp32": "poda 30%",
         "poda30_ncnn_int8": "poda 30% INT8 NCNN", "n416_fp32": "n 416", "n416_ncnn_int8": "n 416 INT8 NCNN",
         "n320_fp32": "n 320", "n320_ncnn_int8": "n 320 INT8 NCNN", "n1024_fp32": "n 1024", "m640_fp32": "m 640"}
lab = [" − ".join(nomes.get(p.strip(), p.strip()) for p in s.split("−")) for s in b.diferenca]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
y = range(len(b))
cor = [AZUL if r_ else TINTA2 for r_ in b.real]
ax.hlines(y, b.ic95_inf, b.ic95_sup, color=cor, linewidth=2)
ax.scatter(b.valor, y, color=cor, s=40, zorder=3, edgecolor="white", linewidth=1.5)
ax.axvline(0, color=TINTA2, linewidth=1)
ax.set_yticks(list(y))
ax.set_yticklabels(lab, fontsize=8)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Δ recall em pontos percentuais (IC 95%, bootstrap pareado, 2.000 reamostragens)")
ax.set_title("Diferenças reais × ruído (cinza = intervalo contém o zero)", loc="left", fontsize=10)
salvar(fig, "bootstrap_recall.png")

# 5. Augmentation
a = pd.read_csv(R / "resumo_aug.csv")
a[["r", "dp"]] = a.R_conf.apply(lambda s: pd.Series(media_dp(s)))
ordem_aug = [("padrao", "Padrão", AZUL), ("aereo", "Aérea", LARANJA), ("nenhum", "Nenhuma", AQUA)]
cfgs = [("n640 fp32", "FP32"), ("n640 int8 onnx", "INT8 ONNX"), ("n640 ncnn int8", "INT8 NCNN")]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
w = 0.26
for i, (k, nome, c) in enumerate(ordem_aug):
    sub = a[a.aug == k].set_index("cfg").loc[[c_ for c_, _ in cfgs]]
    xs = [j + (i - 1) * w for j in range(len(cfgs))]
    ax.bar(xs, sub.r, w - 0.03, yerr=sub.dp, color=c, label=nome,
           error_kw={"ecolor": TINTA2, "elinewidth": 1, "capsize": 2})
ax.set_xticks(range(len(cfgs)))
ax.set_xticklabels([n for _, n in cfgs])
ax.set_ylim(0.4, 0.75)
ax.set_ylabel("Recall (média ± dp, 5 sementes)")
ax.grid(axis="x", visible=False)
ax.legend(title="Augmentation", fontsize=8, title_fontsize=8, ncol=3, loc="upper right")
ax.set_title("n 640: a augmentation padrão do Ultralytics é a melhor", loc="left", fontsize=10)
salvar(fig, "augmentation.png")
